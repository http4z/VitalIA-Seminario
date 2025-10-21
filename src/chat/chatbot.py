# src/chat/chatbot.py
from __future__ import annotations

from typing import Optional, Dict, Any
from PyQt5.QtCore import QObject, QThread, pyqtSignal
from PyQt5.QtGui import QTextCursor
from PyQt5.QtWidgets import QTextEdit, QLineEdit, QPushButton


EMOJI_USER = "🧑‍💬"
EMOJI_BOT  = "🤖"


def _norm(text: str) -> str:
    """Normaliza a texto plano y colapsa dobles saltos -> un solo salto."""
    if text is None:
        return ""
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    while "\n\n" in t:
        t = t.replace("\n\n", "\n")
    return t


class ChatWorker(QObject):
    """
    Worker que ejecuta una respuesta del orquestador (streaming o no) en un hilo.
    Emite solo TEXTO PLANO (la UI se encarga del render).
    """
    finished = pyqtSignal(str)     
    failed = pyqtSignal(str)       
    started = pyqtSignal()        
    progress = pyqtSignal(str)     

    def __init__(self, orq, sesion_id: int, ctx: dict, mensaje: str, stream: bool = True):
        super().__init__()
        self.orq = orq
        self.sesion_id = sesion_id
        self.ctx = ctx or {}
        self.mensaje = mensaje or ""
        self.stream = stream

    def run(self):
        """
        Ejecuta la consulta al orquestador. Si stream=True, emite progress con deltas.
        """
        try:
            self.started.emit()
            if self.stream:
                def on_delta(delta: str):
                    if delta:
                        self.progress.emit(delta)
                ans = self.orq.responder_streaming(
                    sesion_id=self.sesion_id,
                    ctx=self.ctx,
                    mensaje_usuario=self.mensaje,
                    on_delta=on_delta
                )
            else:
                ans = self.orq.responder(
                    sesion_id=self.sesion_id,
                    ctx=self.ctx,
                    mensaje_usuario=self.mensaje
                )
            if not isinstance(ans, str) or len(ans.strip()) < 3:
                raise ValueError("Respuesta vacía o demasiado corta del orquestador.")
            self.finished.emit(ans)
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}")


class ChatBotController(QObject):
    """
    Controlador de chat para la UI:
      - Garantiza impresión segura (texto plano).
      - Maneja sesión/ctx, streaming y estados de la UI.
      - Reemplaza "(pensando…)" en cuanto llega el primer token.
      - Un solo salto de línea entre mensajes.
      - Emojis por rol.
    """

    def __init__(
        self,
        *,
        orq,
        dal,
        chat_view: QTextEdit,
        chat_input: QLineEdit,
        btn_send: QPushButton,
        fallback_text: str = (
            "No he podido procesar tu consulta ahora mismo. "
            "¿Puedes intentar de nuevo con una frase más corta, o preguntarme sobre "
            "tus porcentajes, alimentación o actividad?"
        ),
    ):
        super().__init__()
        self.orq = orq
        self.dal = dal
        self.chat_view = chat_view
        self.chat_input = chat_input
        self.btn_send = btn_send
        self.FALLBACK = fallback_text

        # Estado de sesión/contexto 
        self.current_chat_session_id: Optional[int] = None
        self.current_chat_ctx: dict = {}

        # Estado de streaming/hilo
        self._chat_busy = False
        self._chat_thread: Optional[QThread] = None
        self._chat_worker: Optional[ChatWorker] = None

        # Estado de placeholder
        self._streaming_active = False
        self._first_delta_done = False
        self._thinking_start_pos: Optional[int] = None  # posición en el doc donde empieza el bloque de respuesta

        # Wiring del botón/input
        if hasattr(self.chat_input, "returnPressed"):
            self.chat_input.returnPressed.connect(self.on_chat_send)
        if hasattr(self.btn_send, "clicked"):
            self.btn_send.clicked.connect(self.on_chat_send)

    def reset_with_session(self, sesion_id: int, ctx: Dict[str, Any]):
        """
        Prepara el chat para una sesión NUEVA: limpia el historial visual y
        muestra el saludo inicial del orquestador (texto plano).
        """
        self.current_chat_session_id = sesion_id
        self.current_chat_ctx = ctx or {}
        self.chat_view.clear()
        self._first_delta_done = False
        self._streaming_active = False
        self._thinking_start_pos = None

        init_msg = self.orq.iniciar_para_sesion(
            sesion_id=sesion_id,
            ctx=self.current_chat_ctx,
            limpiar_historial=True
        )  
        self.chat_print("assistant", init_msg)

    def _header_for(self, who: str) -> str:
        return f"Tú {EMOJI_USER}:" if who == "user" else f"VitalIA {EMOJI_BOT}:"

    def _append_text(self, text: str):
        """Inserta texto al final (sin añadir dobles saltos)."""
        c = self.chat_view.textCursor()
        c.movePosition(QTextCursor.End)
        self.chat_view.setTextCursor(c)
        self.chat_view.insertPlainText(text)

    def _replace_from(self, start_pos: int, new_text: str):
        """Reemplaza el contenido desde start_pos hasta el final por new_text."""
        if start_pos is None:
            self._append_text(new_text)
            return
        doc = self.chat_view.document()
        cur = self.chat_view.textCursor()
        cur.setPosition(start_pos)
        cur.movePosition(QTextCursor.End, QTextCursor.KeepAnchor)
        cur.insertText(new_text)
        self.chat_view.setTextCursor(cur)

    def chat_print(self, who: str, text: str):
        """
        Pinta SIEMPRE como texto plano (sin HTML).
        Un solo salto de línea entre mensajes.
        """
        header = self._header_for(who)
        block = f"{header} {_norm(text)}\n"
        self._append_text(block)

    def on_chat_send(self):
        """
        Envía el mensaje del usuario. Si aún no hay sesión, crea una mínima y
        MUESTRA EL SALUDO ANTES de imprimir el mensaje del usuario.
        """
        if self._chat_busy:
            return

        q = (self.chat_input.text() or "").strip()
        if not q:
            return

        # 1) Si no hay sesión, crearla y saludar antes de pintar al usuario
        if self.current_chat_session_id is None:
            tmp_id = self.dal.create_session({
                "ts": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
                "departamento": None, "municipio": None, "sexo": None, "edad": None,
                "peso_kg": None, "estatura_m": None, "imc": None, "glucosa": None, "hba1c": None
            })
            self.current_chat_session_id = tmp_id
            self.current_chat_ctx = {}
            self.chat_view.clear()
            init_msg = self.orq.iniciar_para_sesion(tmp_id, {}, True)  
            self.chat_print("assistant", init_msg)

        # 2) Pinta lo que escribió el usuario y limpia input
        self.chat_print("user", q)
        self.chat_input.clear()

        # 3) Deshabilitar UI durante la generación
        self._chat_busy = True
        self.chat_input.setEnabled(False)
        if self.btn_send is not None:
            self.btn_send.setEnabled(False)

        # 4) Preparar worker + hilo (STREAMING)
        self._chat_thread = QThread(self)
        self._chat_worker = ChatWorker(
            orq=self.orq,
            sesion_id=self.current_chat_session_id,
            ctx=self.current_chat_ctx,
            mensaje=q,
            stream=True
        )
        self._chat_worker.moveToThread(self._chat_thread)

        # Conexiones de ciclo de vida
        self._chat_thread.started.connect(self._chat_worker.run)
        self._chat_worker.started.connect(self._stream_begin)
        self._chat_worker.progress.connect(self._stream_append)
        self._chat_worker.finished.connect(self._on_chat_finished)
        self._chat_worker.failed.connect(self._on_chat_failed)

        # Cierre ordenado del hilo
        self._chat_worker.finished.connect(self._chat_thread.quit)
        self._chat_worker.failed.connect(self._chat_thread.quit)

        # Limpieza de objetos para evitar fugas
        self._chat_thread.finished.connect(self._chat_worker.deleteLater)
        self._chat_thread.finished.connect(self._chat_thread.deleteLater)
        self._chat_worker.finished.connect(lambda: setattr(self, "_chat_worker", None))
        self._chat_thread.finished.connect(lambda: setattr(self, "_chat_thread", None))

        # 5) Arrancar
        self._chat_thread.start()

    # ---------- Streaming (privado) ----------
    def _stream_begin(self):
        """Inserta el placeholder '(pensando…)'. Se reemplazará con el primer token."""
        self._streaming_active = True
        self._first_delta_done = False
        # Guardar posición ANTES de escribir el bloque del bot
        start_pos = self.chat_view.document().characterCount() - 1
        self._thinking_start_pos = start_pos
        header = self._header_for("assistant")
        self._append_text(f"{header} (pensando…)\n")

    def _stream_append(self, delta: str):
        """Reemplaza '(pensando...)' por la respuesta cuando llega el primer token y luego hace append."""
        if not delta:
            return
        delta = _norm(delta)

        if not self._first_delta_done:
            header = self._header_for("assistant")
            new_text = f"{header} {delta}"
            self._replace_from(self._thinking_start_pos, new_text)
            self._first_delta_done = True
        else:
            self._append_text(delta)

    def _stream_end(self):
        """Cierra el bloque del bot con UN solo salto."""
        if not self._streaming_active:
            return
        self._append_text("\n")
        self._streaming_active = False
        self._first_delta_done = False
        self._thinking_start_pos = None

    # ---------- Fin de tarea / errores ----------
    def _chat_enable_ui(self):
        self._chat_busy = False
        self.chat_input.setEnabled(True)
        if self.btn_send is not None:
            self.btn_send.setEnabled(True)
        self.chat_input.setFocus()

    def _on_chat_finished(self, ans_plain_text: str):
        try:
            if self._streaming_active:
                self._stream_end()
            else:
                # Si no hubo streaming (modo no-stream), imprime respuesta completa
                self.chat_print("assistant", ans_plain_text)
        finally:
            self._chat_enable_ui()

    def _on_chat_failed(self, err_msg: str):
        try:
            # Log no crítico
            try:
                self.dal.log_event("ERROR", f"Chat worker falló: {err_msg}", {})
            except Exception:
                pass

            # Cierra bloque de streaming si estaba activo
            if self._streaming_active:
                self._stream_end()

            # Mensaje de respaldo
            self.chat_print("assistant", self.FALLBACK)
        finally:
            self._chat_enable_ui()
