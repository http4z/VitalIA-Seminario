# src/widget_mapa.py
from __future__ import annotations

import time
import json
from pathlib import Path
from typing import Optional, Dict, Callable

from PyQt5 import QtCore, QtWidgets, QtWebEngineWidgets, QtWebChannel


# --- Rutas ---
ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "assets" / "maps"
MAP_HTML = ASSETS_DIR / "map.html"

# Verificación temprana
if not MAP_HTML.exists():
    raise FileNotFoundError(
        f"No se encontró el mapa HTML en {MAP_HTML}. "
        f"Asegúrate de generar/copiar 'map.html' dentro de assets/maps."
    )


class Bridge(QtCore.QObject):
    """
    Objeto puente expuesto al HTML (window.qtBridge) vía QWebChannel.
    El HTML llama a onSelected(id_depto, nombre_muni, muni_key_norm) cuando el usuario
    hace clic en un municipio.
    """
    selectionChanged = QtCore.pyqtSignal(str, str, str)

    @QtCore.pyqtSlot(str, str, str)
    def onSelected(self, dep_id: str, municipio_label: str, muni_key_norm: str):
        self.selectionChanged.emit(dep_id, municipio_label, muni_key_norm)


class MapWidget(QtWidgets.QWidget):
    """
    Widget de mapa basado en QWebEngineView + Leaflet.
    Expone:
      - setSelection(dep_id, municipio_label): centra y resalta un municipio.
      - resetView(): vuelve a la vista país.
      - setMapHtml(path): cambia el HTML del mapa en tiempo de ejecución.
    Emite:
      - selectionChanged(dep_id, municipio_label, muni_key_norm) al clicar en el mapa.
      - loadFailed(reason) si falla la carga del HTML.
    """
    selectionChanged = QtCore.pyqtSignal(str, str, str)
    loadFailed = QtCore.pyqtSignal(str)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)

        # Vista web
        self.view = QtWebEngineWidgets.QWebEngineView(self)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.view)

        # Fondo transparente 
        try:
            self.view.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
            self.view.setStyleSheet("background: transparent;")
        except Exception:
            pass

        # Canal Qt <-> JS
        self.channel = QtWebChannel.QWebChannel(self.view.page())
        self.bridge = Bridge()
        self.channel.registerObject("qtBridge", self.bridge)
        self.view.page().setWebChannel(self.channel)
        self.bridge.selectionChanged.connect(self.selectionChanged.emit)

        # Cache busting (evitar caché del HTML/JS)
        try:
            self.view.page().profile().clearHttpCache()
        except Exception:
            pass

        # Cargar mapa inicial
        self._set_url_with_cache_busting(MAP_HTML)

        # Control de acciones si el HTML aún no está listo
        self._pending_selection: Optional[tuple[str, str]] = None
        self._pending_reset: bool = False

        # Contadores de reintentos para evitar bucles infinitos
        self._retry_max = 25               
        self._retry_count_select = 0
        self._retry_count_reset = 0

        self.view.loadFinished.connect(self._on_load_finished)

    # ------------------ Utilidades internas ------------------
    def _set_url_with_cache_busting(self, path: Path):
        url = QtCore.QUrl.fromLocalFile(str(path)).toString() + f"?v={int(time.time())}"
        self.view.setUrl(QtCore.QUrl(url))

    def _on_load_finished(self, ok: bool):
        """
        Cuando el HTML termina de cargar, reintenta cualquier acción pendiente
        (reset de vista o selección).
        """
        if not ok:
            self.loadFailed.emit("No se pudo cargar el mapa (map.html).")
            return

        # Reset pendiente solicitado antes de que cargara el HTML
        if self._pending_reset:
            self._pending_reset = False
            self.resetView()

        # Selección pendiente solicitada antes de que cargara el HTML
        if self._pending_selection:
            dep_id, muni = self._pending_selection
            self._pending_selection = None
            self.setSelection(dep_id, muni)

    def _run_js_with_retry(
        self,
        js_builder: Callable[[], str],
        which: str,
        inc_counter: Callable[[], int],
        reset_counter: Callable[[], None],
        mark_pending: Callable[[], None],
        interval_ms: int = 200
    ):
        """
        Ejecuta un fragmento JS con reintentos si la función aún no está disponible.
        - js_builder(): retorna el JS a ejecutar.
        - which: "select" | "reset" (para diferenciar contadores).
        - inc_counter(): incrementa y devuelve el valor actual del contador.
        - reset_counter(): resetea el contador a 0.
        - mark_pending(): marca la acción como pendiente para reintento.
        """
        if self.view.url().isEmpty():
            mark_pending()
            return

        def _cb(ok):
            if ok:
                reset_counter()
                return
            current = inc_counter()
            if current <= self._retry_max:
                QtCore.QTimer.singleShot(interval_ms, lambda: self.view.page().runJavaScript(js_builder(), _cb))
            else:
                reset_counter()
                if which == "select":
                    pass
                elif which == "reset":
                    pass

        self.view.page().runJavaScript(js_builder(), _cb)

    def setSelection(self, dep_id: str, municipio_label: str):
        """
        Llamada desde los combos (Qt) para centrar/resaltar municipio.
        Ejecuta window.selectFromQt(dep_id, muni_label) del HTML.
        Usa json.dumps para evitar errores de parseo JS ('Unexpected token ,').
        Reintenta si la función aún no está disponible.
        """
        def js_builder() -> str:
            return (
                "(function(){"
                "  try {"
                "    if (typeof window.selectFromQt === 'function') {"
                f"      window.selectFromQt({json.dumps(dep_id)}, {json.dumps(municipio_label)});"
                "      return true;"
                "    }"
                "    return false;"
                "  } catch(e) {"
                "    return false;"
                "  }"
                "})();"
            )

        def inc_counter() -> int:
            self._pending_selection = (dep_id, municipio_label)
            self._retry_count_select += 1
            return self._retry_count_select

        def reset_counter():
            self._retry_count_select = 0
            self._pending_selection = None

        def mark_pending():
            self._pending_selection = (dep_id, municipio_label)

        self._run_js_with_retry(js_builder, "select", inc_counter, reset_counter, mark_pending)

    def resetView(self):
        """
        Vuelve a la vista país (sin muni seleccionada).
        Ejecuta window.resetView() del HTML (si existe) y reintenta si aún no está lista.
        """
        def js_builder() -> str:
            return (
                "(function(){"
                "  try {"
                "    if (typeof window.resetView === 'function') {"
                "      window.resetView();"
                "      return true;"
                "    }"
                "    return false;"
                "  } catch(e) {"
                "    return false;"
                "  }"
                "})();"
            )

        def inc_counter() -> int:
            self._pending_reset = True
            self._retry_count_reset += 1
            return self._retry_count_reset

        def reset_counter():
            self._retry_count_reset = 0
            self._pending_reset = False

        def mark_pending():
            self._pending_reset = True

        self._run_js_with_retry(js_builder, "reset", inc_counter, reset_counter, mark_pending)

    def setMapHtml(self, path: Path):
        """
        Cambia el HTML del mapa en tiempo de ejecución.
        Resetea estados pendientes y carga el nuevo archivo.
        """
        if not isinstance(path, Path):
            path = Path(path)
        if not path.exists():
            raise FileNotFoundError(str(path))

        self._pending_selection = None
        self._pending_reset = False
        self._retry_count_select = 0
        self._retry_count_reset = 0

        self._set_url_with_cache_busting(path)


# ------------------ Diálogo modal que reutiliza MapWidget ------------------
class MapDialog(QtWidgets.QDialog):
    """
    Diálogo modal de selección. Reutiliza MapWidget internamente y cierra
    devolviendo la selección cuando el usuario hace clic en un municipio.
    """
    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("Seleccionar municipio en mapa")
        self.resize(900, 650)

        self.map = MapWidget(self)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(self.map)

        # Resultado estándar: {"dep_id": str, "municipio_label": str, "mun_key": str}
        self.result: Optional[Dict[str, str]] = None

        self.map.selectionChanged.connect(self._on_selected)

        # Botón cancelar
        btn_row = QtWidgets.QHBoxLayout()
        btn_cancel = QtWidgets.QPushButton("Cancelar")
        btn_cancel.clicked.connect(self.reject)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_cancel)
        layout.addLayout(btn_row)

        # Vista inicial
        self.map.resetView()

    @QtCore.pyqtSlot(str, str, str)
    def _on_selected(self, dep_id_from_map: str, municipio_label: str, muni_key_norm: str):
        self.result = {
            "dep_id": dep_id_from_map,
            "municipio_label": municipio_label,
            "mun_key": muni_key_norm
        }
        self.accept()


def select_municipio(parent: Optional[QtWidgets.QWidget] = None) -> Optional[Dict[str, str]]:
    """
    Helper para abrir el diálogo modal y devolver una selección:
    {"dep_id": str, "municipio_label": str, "mun_key": str} o None si se cancela.
    """
    dlg = MapDialog(parent)
    if dlg.exec_() == QtWidgets.QDialog.Accepted:
        return dlg.result
    return None


__all__ = ["MapWidget", "MapDialog", "select_municipio"]
