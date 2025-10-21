# src/app_vitalia.py
from __future__ import annotations

import os, sys, json, datetime
from pathlib import Path
from typing import Optional

from PyQt5.QtCore import Qt, QSize, pyqtSignal
from PyQt5.QtGui import QFont, QIntValidator, QDoubleValidator, QIcon
from PyQt5.QtWidgets import (
    QApplication, QWidget, QMainWindow, QLabel, QLineEdit, QComboBox, QPushButton,
    QVBoxLayout, QHBoxLayout, QFormLayout, QMessageBox, QSplitter, QTextEdit,
    QSpacerItem, QSizePolicy, QGridLayout, QGroupBox, QScrollArea, QFrame, QCheckBox
)

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# -------- Imports --------
try:
    from VitalIA.src.widget_mapa import MapWidget
except Exception:
    try:
        from src.widget_mapa import MapWidget
    except Exception:
        from src.widget_mapa import MapWidget

try:
    from VitalIA.src.vitalia_core import (
        load_priors_recent, load_geo_index, assemble_priors,
        load_policy_from_db_fallback_json, load_thresholds_for,
        load_models, predict_with_model,
        riesgo_base, adjust_with_context,
        DAL,
        register_prediction_event_and_maybe_autotrain,
        AUTOTRAIN_LOG, STATE_FILE,
        reset_prediction_counter_on_exit,
    )
except Exception:
    from src.vitalia_core import (
        load_priors_recent, load_geo_index, assemble_priors,
        load_policy_from_db_fallback_json, load_thresholds_for,
        load_models, predict_with_model,
        riesgo_base, adjust_with_context,
        DAL,
        register_prediction_event_and_maybe_autotrain,
        AUTOTRAIN_LOG, STATE_FILE,
        reset_prediction_counter_on_exit,
    )

try:
    from src.chat.orquestador import OrquestadorChat
except Exception:
    from VitalIA.src.chat.orquestador import OrquestadorChat

try:
    from src.chat.chatbot import ChatBotController
except Exception:
    from VitalIA.src.chat.chatbot import ChatBotController


FIXED_BANDS = {"diabetes": (0.33, 0.66), "obesidad": (0.33, 0.66)}

def class_by_fixed_bands(p: float, p33: float, p66: float) -> str:
    return "BAJO" if p < p33 else ("MEDIO" if p < p66 else "ALTO")


class ResultsPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("ResultsPanel")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(12)

        self.card = QGroupBox("Resumen")
        self.card.setObjectName("Card")
        cl = QGridLayout(self.card)
        cl.setContentsMargins(12, 8, 12, 12)
        cl.setHorizontalSpacing(18)

        big_font = QFont(); big_font.setPointSize(18); big_font.setBold(True)
        small = QFont(); small.setPointSize(10)

        self.lbl_d_title = QLabel("Diabetes"); self.lbl_d_title.setFont(small)
        self.lbl_d = QLabel("-- % | -"); self.lbl_d.setFont(big_font); self.lbl_d.setObjectName("PillGreen")

        self.lbl_o_title = QLabel("Obesidad"); self.lbl_o_title.setFont(small)
        self.lbl_o = QLabel("-- % | -"); self.lbl_o.setFont(big_font); self.lbl_o.setObjectName("PillGreen")

        self.lbl_d.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.lbl_o.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        cl.setColumnStretch(0, 1); cl.setColumnStretch(1, 1)

        cl.addWidget(self.lbl_d_title, 0, 0); cl.addWidget(self.lbl_d, 1, 0)
        cl.addWidget(self.lbl_o_title, 0, 1); cl.addWidget(self.lbl_o, 1, 1)

        self.group_cmp = QGroupBox("Comparación con tu municipio")
        cml = QVBoxLayout(self.group_cmp); cml.setContentsMargins(12, 8, 12, 6)
        self.fig_cmp, self.ax_cmp = plt.subplots(figsize=(7.8, 3.2), dpi=100)
        self.canvas_cmp = FigureCanvas(self.fig_cmp)
        self.canvas_cmp.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.canvas_cmp.setMinimumHeight(280)
        cml.addWidget(self.canvas_cmp)

        self.lbl_cmp_note = QLabel(
            "Notas: ‘Tú’ = probabilidad personal estimada (en % y ≈/100).  "
            "‘Municipio (Diabetes)’ = tasa anual reportada por MSPAS.  "
            "‘Municipio (Obesidad)’ = prevalencia SO+OB."
        )
        self.lbl_cmp_note.setWordWrap(True)
        self.lbl_cmp_note.setStyleSheet("color:#6b7280; font-size:11px;")
        cml.addWidget(self.lbl_cmp_note)

        self.group_ref = QGroupBox("Referencia saludable (misma edad/sexo/municipio)")
        rl = QVBoxLayout(self.group_ref); rl.setContentsMargins(12, 8, 12, 10)
        self.fig_ref, self.ax_ref = plt.subplots(figsize=(7.8, 3.2), dpi=100)
        self.canvas_ref = FigureCanvas(self.fig_ref)
        self.canvas_ref.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.canvas_ref.setMinimumHeight(280)
        rl.addWidget(self.canvas_ref)

        self.group_exp = QGroupBox("Cómo se construyó tu resultado")
        el = QVBoxLayout(self.group_exp); el.setContentsMargins(12, 8, 12, 12)
        self.lbl_explain = QLabel(""); self.lbl_explain.setWordWrap(True)
        el.addWidget(self.lbl_explain)

        lay.addWidget(self.card); lay.addWidget(self.group_cmp); lay.addWidget(self.group_ref); lay.addWidget(self.group_exp)
        self.setVisible(False)

        self.setStyleSheet("""
        #ResultsPanel QGroupBox { border: 1px solid #d6dee6; border-radius: 10px; margin-top: 10px; }
        #ResultsPanel QGroupBox::title { subcontrol-origin: margin; left: 12px; top: 4px; padding: 0 4px; color: #334155; font-weight: 600; }
        #Card { border: 1px solid #cfe7ff; background: #f8fbff; border-radius: 12px; }
        QLabel#PillGreen, QLabel#PillAmber, QLabel#PillRed {
            padding: 8px 12px; border-radius: 12px; min-width: 360px; qproperty-alignment: AlignCenter; color: white; font-weight: 800;
        }
        QLabel#PillGreen { background: #10b981; }
        QLabel#PillAmber { background: #f59e0b; }
        QLabel#PillRed   { background: #ef4444; }
        """)

        plt.rcParams.update({
            "axes.edgecolor": "#e5e7eb","axes.labelcolor": "#334155","xtick.color": "#334155","ytick.color": "#334155",
            "grid.color":"#e5e7eb","figure.facecolor":"#ffffff","axes.facecolor":"#ffffff","font.size": 10
        })

        self._band_lines = (33.0, 66.0)

    @staticmethod
    def _pill_name_for(p: float, p33: float, p66: float) -> str:
        if p < p33: return "PillGreen"
        if p < p66: return "PillAmber"
        return "PillRed"

    def set_pills(self, p_diab: float, p_ob: float,
                  p33_d: float, p66_d: float, p33_o: float, p66_o: float,
                  clase_d: str, clase_o: str):
        pct_d = f"{p_diab*100:.1f}%"; pct_o = f"{p_ob*100:.1f}%"
        self.lbl_d.setText(f"{pct_d} | {clase_d}")
        self.lbl_o.setText(f"{pct_o} | {clase_o}")
        self.lbl_d.setToolTip("Escala: 0–33% BAJO (verde) • 33–66% MEDIO (amarillo) • ≥66% ALTO (rojo)")
        self.lbl_o.setToolTip("Escala: 0–33% BAJO (verde) • 33–66% MEDIO (amarillo) • ≥66% ALTO (rojo)")

        self.lbl_d.setObjectName(self._pill_name_for(p_diab, p33_d, p66_d))
        self.lbl_d.style().unpolish(self.lbl_d); self.lbl_d.style().polish(self.lbl_d)
        self.lbl_o.setObjectName(self._pill_name_for(p_ob, p33_o, p66_o))
        self.lbl_o.style().unpolish(self.lbl_o); self.lbl_o.style().polish(self.lbl_o)

        self._band_lines = (p33_d * 100.0, p66_d * 100.0)

    def _finish_axes(self, ax, ymax):
        ymax = max(5, min(100, ymax * 1.25))
        ax.set_ylim(0, ymax); ax.set_ylabel("%")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
        p33, p66 = self._band_lines
        for v in (p33, p66):
            if 0 < v < ymax:
                ax.axhline(v, linestyle="--", linewidth=1, color="#94a3b8", alpha=0.6)

    def _label_bars(self, bars, ax):
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax.text(b.get_x() + b.get_width()/2, h + 0.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=9)

    def _adjust_margins(self, fig, bottom=0.22):
        fig.subplots_adjust(left=0.08, right=0.80, top=0.90, bottom=bottom)

    def plot_compare(self, p_diab: float, p_ob: float,
                     tasa_diab_muni: float | None, prev_soob_muni: float | None):
        self.fig_cmp.set_size_inches(7.8, 3.2, forward=True)
        self.ax_cmp.clear()
        labels = ["Diabetes", "Obesidad"]
        user = [p_diab * 100.0, p_ob * 100.0]
        muni = [
            (np.nan if (tasa_diab_muni is None or np.isnan(tasa_diab_muni)) else float(tasa_diab_muni) * 100.0),
            (np.nan if (prev_soob_muni is None or np.isnan(prev_soob_muni)) else float(prev_soob_muni) * 100.0),
        ]
        x = np.arange(len(labels)); w = 0.35
        bars_user = self.ax_cmp.bar(x - w/2, user, width=w, label="Tú", edgecolor="#1f2937", linewidth=0.4, zorder=3)
        muni_heights = [0.0 if np.isnan(v) else v for v in muni]
        bars_muni = self.ax_cmp.bar(x + w/2, muni_heights, width=w, label="Municipio", edgecolor="#1f2937", linewidth=0.4, zorder=3)
        self._label_bars(bars_user, self.ax_cmp)
        for rect, v in zip(bars_muni, muni):
            if np.isnan(v):
                self.ax_cmp.text(rect.get_x() + rect.get_width()/2, 2.0, "s/d", ha="center", va="bottom", fontsize=9, color="#6b7280")
            else:
                self.ax_cmp.text(rect.get_x() + rect.get_width()/2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
        self.ax_cmp.set_xticks(x); self.ax_cmp.set_xticklabels(labels)
        usable = user + [v for v in muni if not np.isnan(v)]
        top = max(usable) if len(usable) else 5.0
        self._finish_axes(self.ax_cmp, ymax=top)
        self._adjust_margins(self.fig_cmp, bottom=0.24)
        self.canvas_cmp.draw_idle()

    def plot_reference(self, p_diab_user, p_ob_user, p_diab_ref, p_ob_ref):
        self.fig_ref.set_size_inches(7.8, 3.2, forward=True)
        self.ax_ref.clear()
        labels = ["Diabetes", "Obesidad"]
        user = [p_diab_user * 100, p_ob_user * 100]
        ref  = [p_diab_ref * 100,  p_ob_ref * 100]
        x = np.arange(len(labels)); w = 0.35
        bars1 = self.ax_ref.bar(x - w/2, user, width=w, label="Tú", edgecolor="#1f2937", linewidth=0.4)
        bars2 = self.ax_ref.bar(x + w/2, ref,  width=w, label="Ideal", edgecolor="#1f2937", linewidth=0.4)
        self.ax_ref.set_xticks(x); self.ax_ref.set_xticklabels(labels)
        self._finish_axes(self.ax_ref, ymax=max(user + ref))
        self._label_bars(bars1, self.ax_ref); self._label_bars(bars2, self.ax_ref)
        self._adjust_margins(self.fig_ref, bottom=0.22)
        self.canvas_ref.draw_idle()

    def set_explanation(self, text: str):
        self.lbl_explain.setText(text)

    def reveal(self):
        if not self.isVisible():
            self.setVisible(True)
            self.fig_cmp.set_size_inches(7.8, 3.2, forward=True)
            self.fig_ref.set_size_inches(7.8, 3.2, forward=True)
            self.canvas_cmp.draw_idle()
            self.canvas_ref.draw_idle()


class VitalIAWindow(QMainWindow):
    selectionChanged = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("VitalIA - Evaluación de Riesgo (Offline)")
        self.setMinimumSize(QSize(1200, 720))
        # === ICONO DE LA APP ===
        ico_path = Path("assets/app.ico")
        if ico_path.exists():
            self.setWindowIcon(QIcon(str(ico_path)))

        self._apply_theme()

        self.dal = DAL
        try:
            ok = self.dal.ping()
            if not ok:
                print("[WARN] DAL no responde a ping().")
        except Exception as e:
            print(f"[WARN] DAL ping falló: {e}")

        self.priors = load_priors_recent()
        self.models = load_models()
        self.policy = load_policy_from_db_fallback_json()

        th_d = load_thresholds_for("diabetes", self.models["names"]["diabetes"])
        th_o = load_thresholds_for("obesidad", self.models["names"]["obesidad"])
        self.model_bands = {
            "diabetes": (th_d or {}).get("decision_thresholds", {}).get("bands"),
            "obesidad": (th_o or {}).get("decision_thresholds", {}).get("bands"),
        }

        self.bands = FIXED_BANDS.copy()

        self.geo_deps, self.geo_munis_by_dep, self.dep_id_to_label = load_geo_index()
        self.dep_label_to_id = {v: k for k, v in self.dep_id_to_label.items()}

        self.orq = OrquestadorChat(self.dal)

        form = QWidget()
        form_layout = QFormLayout(form)
        form_layout.setLabelAlignment(Qt.AlignRight)

        self.cmb_dep = QComboBox()
        self.cmb_dep.addItem("— Selecciona —", userData="")
        for dep_id, dep_nm in self.geo_deps:
            self.cmb_dep.addItem(dep_nm, userData=dep_id)
        self.cmb_dep.currentIndexChanged.connect(self.on_dep_changed)

        self.cmb_mun = QComboBox()
        self.cmb_mun.addItem("— Selecciona —")
        self.cmb_mun.setEnabled(False)
        self.cmb_mun.currentIndexChanged.connect(self.on_mun_changed)

        self.cmb_sexo = QComboBox(); self.cmb_sexo.addItems(["Hombre", "Mujer"])

        self.txt_edad = QLineEdit(); self.txt_edad.setPlaceholderText("años")
        self.txt_edad.setValidator(QIntValidator(0, 120, self))

        peso_row = QWidget(); peso_layout = QHBoxLayout(peso_row); peso_layout.setContentsMargins(0,0,0,0)
        self.txt_peso = QLineEdit(); self.txt_peso.setPlaceholderText("lb (ej. 165)")
        self.cmb_peso_u = QComboBox(); self.cmb_peso_u.addItems(["lb", "kg"])
        self.txt_peso.setValidator(QDoubleValidator(0.0, 1000.0, 2, self))
        peso_layout.addWidget(self.txt_peso); peso_layout.addWidget(self.cmb_peso_u)

        est_row = QWidget(); est_layout = QHBoxLayout(est_row); est_layout.setContentsMargins(0,0,0,0)
        self.txt_est = QLineEdit(); self.txt_est.setPlaceholderText("cm (ej. 170)")
        self.cmb_est_u = QComboBox(); self.cmb_est_u.addItems(["cm", "m", "in"])
        self.txt_est.setValidator(QDoubleValidator(0.0, 300.0, 2, self))
        est_layout.addWidget(self.txt_est); est_layout.addWidget(self.cmb_est_u)

        self.txt_glu = QLineEdit(); self.txt_glu.setPlaceholderText("mg/dL (ej. 110)")
        self.txt_a1c = QLineEdit(); self.txt_a1c.setPlaceholderText("% HbA1c (ej. 6.1)")
        self.txt_glu.setValidator(QDoubleValidator(0.0, 1000.0, 2, self))
        self.txt_a1c.setValidator(QDoubleValidator(0.0, 20.0, 2, self))

        self.chk_fasting = QCheckBox("Medido en ayunas (FPG)")

        self.sec_label = QLabel("Estilo de vida y antecedentes")
        self.sec_label.setObjectName("SectionLabel")

        self.cmb_activa = QComboBox(); self.cmb_activa.addItems(["Sí", "No"])
        self.cmb_frutas = QComboBox(); self.cmb_frutas.addItems(["Todos los días", "No todos los días"])
        self.cmb_htamed = QComboBox(); self.cmb_htamed.addItems(["Sí", "No"])
        self.cmb_glu_prev = QComboBox(); self.cmb_glu_prev.addItems(["Sí", "No"])
        self.cmb_fam_dm = QComboBox(); self.cmb_fam_dm.addItems(["No", "Parientes lejanos", "Padres/hermanos/hijos"])

        self.btn_calc = QPushButton("Calcular riesgo")
        self.btn_calc.clicked.connect(self.on_calcular)
        self.btn_calc.setToolTip("Calcula y, si corresponde, dispara un autoentrenamiento en segundo plano.")

        self.results_panel = ResultsPanel()
        self.chk_trace = QCheckBox("Traza detallada en consola y logs")

        form_layout.addRow("Departamento:", self.cmb_dep)
        form_layout.addRow("Municipio:", self.cmb_mun)
        form_layout.addRow("Sexo:", self.cmb_sexo)
        form_layout.addRow("Edad:", self.txt_edad)
        form_layout.addRow("Peso:", peso_row)
        form_layout.addRow("Estatura:", est_row)
        form_layout.addRow("Glucosa:", self.txt_glu)
        form_layout.addRow(self.chk_fasting)
        form_layout.addRow("HbA1c (opcional):", self.txt_a1c)

        form_layout.addRow(self.sec_label)
        form_layout.addRow("¿30 min actividad física diarios?", self.cmb_activa)
        form_layout.addRow("¿Come frutas/verduras?", self.cmb_frutas)
        form_layout.addRow("¿Medicación para hipertensión?", self.cmb_htamed)
        form_layout.addRow("¿Glucosa alta previa?", self.cmb_glu_prev)
        form_layout.addRow("¿Familia con diabetes?", self.cmb_fam_dm)

        form_layout.addRow(self.chk_trace)
        form_layout.addRow(self.btn_calc)

        left_container = QWidget()
        left_v = QVBoxLayout(left_container)
        left_v.setContentsMargins(8, 8, 8, 8)
        left_v.setSpacing(10)
        left_v.addWidget(form)
        left_v.addItem(QSpacerItem(20, 6, QSizePolicy.Minimum, QSizePolicy.Fixed))
        left_v.addWidget(self.results_panel)
        left_v.addStretch(1)

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.NoFrame)
        left_scroll.setWidget(left_container)

        right = QWidget()
        right_layout = QVBoxLayout(right); right_layout.setContentsMargins(0, 0, 0, 0)

        self.map = MapWidget(self)
        self.map.setMinimumHeight(420)
        self.map.selectionChanged.connect(self.on_map_selected)

        self.chat_view = QTextEdit(); self.chat_view.setReadOnly(True)
        self.chat_input = QLineEdit(); self.chat_input.setPlaceholderText("Pregúntame sobre lo que ves…")
        self._btn_send_ref = QPushButton("Enviar")

        self.chat = ChatBotController(
            orq=self.orq,
            dal=self.dal,
            chat_view=self.chat_view,
            chat_input=self.chat_input,
            btn_send=self._btn_send_ref,
        )

        row = QHBoxLayout(); row.addWidget(self.chat_input); row.addWidget(self._btn_send_ref)

        WELCOME_MSG = (
            "¡Hola! Soy VitalIA 👋\n\n"
            "Puedo ayudarte a entender tu riesgo de diabetes y obesidad, "
            "y darte recomendaciones simples sobre alimentación y actividad física.\n\n"
            "👉 Para empezar, ingresa tus datos a la izquierda (edad, peso/estatura, glucosa y opcional HbA1c) "
            "y selecciona tu municipio. Cuando calculemos tus resultados, te explicaré qué significan y "
            "qué pasos prácticos puedes tomar desde hoy.\n\n"
            "Si ya tienes dudas, pregúntame con confianza."
        )

        right_layout.addWidget(self.map)
        right_layout.addWidget(self.chat_view)
        right_layout.addLayout(row)
        self.chat.chat_print("assistant", WELCOME_MSG)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_scroll)
        splitter.addWidget(right)
        splitter.setSizes([640, 740])
        self.setCentralWidget(splitter)

        self.map.resetView()
        self._refresh_autotrain_visual()

    def _apply_theme(self):
        self.setStyleSheet("""
        QMainWindow { background: #f6f8fb; }
        QLabel { color: #0f172a; }
        QLineEdit, QComboBox { background: #ffffff; border: 1px solid #d6dee6; border-radius: 6px; padding: 6px; }
        QLabel#SectionLabel { color:#334155; font-weight:700; padding:8px 0 2px 0; border: none; }
        QPushButton { background: #2563eb; color: white; padding: 10px 12px; border-radius: 8px; font-weight: 600; }
        QPushButton:hover { background: #1e40af; }
        QFrame[frameShape="4"] { color: #d6dee6; }
        """)

    def _refresh_models_and_policy(self) -> None:
        try:
            self.models = load_models()
            self.policy = load_policy_from_db_fallback_json()
            self.priors = load_priors_recent()
            th_d = load_thresholds_for("diabetes", self.models["names"]["diabetes"])
            th_o = load_thresholds_for("obesidad", self.models["names"]["obesidad"])
            self.model_bands = {
                "diabetes": (th_d or {}).get("decision_thresholds", {}).get("bands"),
                "obesidad": (th_o or {}).get("decision_thresholds", {}).get("bands"),
            }
        except Exception as e:
            try:
                self.dal.log_event("ERROR", f"Refresh modelos/policy falló: {e}", {})
            except Exception:
                pass

    def on_dep_changed(self, _):
        dep_id = str(self.cmb_dep.currentData() or "").strip()
        if not dep_id:
            self.cmb_mun.blockSignals(True); self.cmb_mun.clear()
            self.cmb_mun.addItem("— Selecciona —"); self.cmb_mun.setEnabled(False)
            self.cmb_mun.blockSignals(False); self.map.resetView(); return
        muni_list = self.geo_munis_by_dep.get(dep_id, [])
        self.cmb_mun.blockSignals(True); self.cmb_mun.clear(); self.cmb_mun.addItem("— Selecciona —")
        for m in muni_list: self.cmb_mun.addItem(m)
        self.cmb_mun.setEnabled(True); self.cmb_mun.setCurrentIndex(0); self.cmb_mun.blockSignals(False)
        self.map.resetView()

    def on_mun_changed(self, _):
        if self.cmb_mun.currentIndex() <= 0:
            self.map.resetView(); return
        self.sync_to_map()

    def sync_to_map(self):
        if not hasattr(self, "map") or self.map is None:
            return
        dep_id = str(self.cmb_dep.currentData() or "").strip()
        muni_label = self.cmb_mun.currentText().strip()
        if dep_id and self.cmb_mun.currentIndex() > 0 and muni_label:
            self.map.setSelection(dep_id, muni_label)
        else:
            self.map.resetView()

    def on_map_selected(self, dep_id_from_map: str, municipio_label: str, muni_key_norm: str):
        for i in range(self.cmb_dep.count()):
            if str(self.cmb_dep.itemData(i) or "") == str(dep_id_from_map):
                if self.cmb_dep.currentIndex() != i: self.cmb_dep.setCurrentIndex(i)
                break
        if not self.cmb_mun.isEnabled(): self.cmb_mun.setEnabled(True)
        for i in range(1, self.cmb_mun.count()):
            if self.cmb_mun.itemText(i).strip().upper() == municipio_label.strip().upper():
                if self.cmb_mun.currentIndex() != i: self.cmb_mun.setCurrentIndex(i)
                break

    def parse_float(self, txt: str):
        t = txt.strip().replace(",", ".")
        return float(t) if t else np.nan

    def compute_imc_from_inputs(self):
        peso_val = self.parse_float(self.txt_peso.text())
        est_val = self.parse_float(self.txt_est.text())
        u_p = self.cmb_peso_u.currentText(); u_e = self.cmb_est_u.currentText()
        if np.isnan(peso_val) or np.isnan(est_val):
            return np.nan, np.nan, np.nan
        peso_kg = peso_val * 0.45359237 if u_p == "lb" else peso_val
        if u_e == "cm":   est_m = est_val / 100.0
        elif u_e == "in": est_m = est_val * 0.0254
        else:             est_m = est_val
        if est_m <= 0: return np.nan, peso_kg, est_m
        imc = peso_kg / (est_m ** 2)
        return imc, peso_kg, est_m

    def _validate_geo_selected(self) -> bool:
        if self.cmb_dep.currentIndex() <= 0:
            QMessageBox.warning(self, "Ubicación requerida", "Selecciona un **Departamento**."); return False
        if self.cmb_mun.currentIndex() <= 0:
            QMessageBox.warning(self, "Ubicación requerida", "Selecciona un **Municipio**."); return False
        return True

    def _tail_autotrain_log(self, max_lines: int = 60) -> list[str]:
        try:
            p = Path(AUTOTRAIN_LOG)
            if not p.exists(): return ["(autotrain.log no existe aún)"]
            data = p.read_text(encoding="utf-8", errors="ignore").splitlines()
            if not data: return ["(autotrain.log está vacío)"]
            return data[-max_lines:]
        except Exception as e:
            return [f"(no pude leer autotrain.log: {e})"]

    def _read_state_json(self) -> dict:
        try:
            p = Path(STATE_FILE)
            if p.exists():
                return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
        return {}

    def _refresh_autotrain_visual(self):
        st = self._read_state_json()
        in_prog = bool(st.get("autotrain_in_progress"))
        last_start = st.get("last_start_local")
        last_train = st.get("last_train_local")
        tip = "Calcular riesgo"
        if in_prog: tip += " • (Autoentrenamiento EN CURSO)"
        if last_start: tip += f"\nÚltimo inicio de entrenamiento: {last_start}"
        if last_train: tip += f"\nÚltima finalización de entrenamiento: {last_train}"
        self.btn_calc.setToolTip(tip)

    def on_calcular(self):
        if not self._validate_geo_selected(): return
        self._refresh_models_and_policy()

        dep_label = self.cmb_dep.currentText()
        mun = self.cmb_mun.currentText()

        sexo_ui = self.cmb_sexo.currentText().strip().upper()
        sexo = "H" if sexo_ui.startswith("H") else "M"

        edad = self.parse_float(self.txt_edad.text())
        glu = self.parse_float(self.txt_glu.text())
        a1c = self.parse_float(self.txt_a1c.text())
        fasting = bool(self.chk_fasting.isChecked())

        imc, peso_kg, est_m = self.compute_imc_from_inputs()

        if np.isnan(edad) or np.isnan(imc) or np.isnan(glu):
            QMessageBox.warning(self, "Datos faltantes",
                                "Edad, Peso y Estatura (para IMC) y Glucosa son obligatorios. HbA1c es opcional.")
            return
        if not (18 <= edad <= 90):
            QMessageBox.warning(self, "Edad inválida", "La edad debe estar entre 18 y 90 años."); return
        if not (30 <= peso_kg <= 300):
            QMessageBox.warning(self, "Peso fuera de rango", "Peso esperado entre 30 y 300 kg. Verifica unidades (lb/kg)."); return
        if not (1.2 <= est_m <= 2.3):
            QMessageBox.warning(self, "Estatura fuera de rango", "Estatura esperada entre 120 y 230 cm. Verifica unidades (cm/m/in)."); return
        if not (10 <= imc <= 60):
            QMessageBox.warning(self, "IMC fuera de rango", "IMC esperado entre 10 y 60 kg/m²."); return

        warn_msgs = []
        if not (30 <= glu <= 800):
            warn_msgs.append("Glucosa fuera de los rangos usuales (30–800 mg/dL). Si el valor es real, consulta a tu médico.")
        if not (np.isnan(a1c) or (3.0 <= a1c <= 18.0)):
            warn_msgs.append("HbA1c fuera de los rangos usuales (3.0–18.0%). Si el valor es real, consulta a tu médico.")
        if warn_msgs:
            QMessageBox.warning(self, "Advertencia", "\n".join(warn_msgs))

        pri = assemble_priors(dep_label, mun, self.priors)
        prev_soob = pri["prev_soob"]; tasa_d = pri["tasa_diabetes"]

        row = pd.DataFrame([{
            "sexo": sexo, "edad": edad, "imc": imc, "glucosa": glu, "hba1c": a1c,
            "prev_soob": prev_soob, "tasa_diabetes": tasa_d,
            "pob_total": pri["pob_total"], "pob_h": pri["pob_h"], "pob_m": pri["pob_m"],
        }])

        life = {
            "act_fisica": self.cmb_activa.currentText(),
            "frutas": self.cmb_frutas.currentText(),
            "med_hta": self.cmb_htamed.currentText(),
            "glu_previa": self.cmb_glu_prev.currentText(),
            "fam_dm": self.cmb_fam_dm.currentText(),
        }

        mdl_d = self.models.get("diabetes")
        if mdl_d is not None:
            try: p_d_model = predict_with_model(mdl_d, row)
            except Exception: p_d_model = riesgo_base(edad, sexo, imc, glu, a1c, prev_soob, tasa_d, "diabetes")
        else:
            p_d_model = riesgo_base(edad, sexo, imc, glu, a1c, prev_soob, tasa_d, "diabetes")

        mdl_o = self.models.get("obesidad")
        if mdl_o is not None:
            try: p_o_model = predict_with_model(mdl_o, row)
            except Exception: p_o_model = riesgo_base(edad, sexo, imc, glu, a1c, prev_soob, tasa_d, "obesidad")
        else:
            p_o_model = riesgo_base(edad, sexo, imc, glu, a1c, prev_soob, tasa_d, "obesidad")

        p_o_base = riesgo_base(edad, sexo, imc, glu, a1c, prev_soob, tasa_d, "obesidad")
        p_o_blend = 0.70 * p_o_model + 0.30 * p_o_base
        piso_prev = 0.25 * (prev_soob if (prev_soob is not None and not np.isnan(prev_soob)) else 0.02)
        p_o_blend = max(p_o_blend, piso_prev, 0.001); p_o_blend = float(np.clip(p_o_blend, 0.0, 1.0))

        ctx_w = (self.policy.get("context_weights") or {})
        p_d_adj, lines_d = adjust_with_context("diabetes", p_d_model, fasting, life, ctx_w)
        p_o_adj, lines_o = adjust_with_context("obesidad", p_o_blend, fasting, life, ctx_w)

        p33_d, p66_d = self.bands["diabetes"]; p33_o, p66_o = self.bands["obesidad"]
        p_d_shown = float(np.clip(p_d_adj, 0.0, 1.0)); p_o_shown = float(np.clip(p_o_adj, 0.0, 1.0))
        clase_d = class_by_fixed_bands(p_d_shown, p33_d, p66_d)
        clase_o = class_by_fixed_bands(p_o_shown, p33_o, p66_o)

        self.results_panel.reveal()
        self.results_panel.set_pills(p_d_shown, p_o_shown, p33_d, p66_d, p33_o, p66_o, clase_d, clase_o)
        self.results_panel.plot_compare(p_d_shown, p_o_shown, tasa_d, prev_soob)

        imc_ideal = 22.0; glu_ideal = 90.0; a1c_ideal = 5.2
        p_d_ideal = riesgo_base(edad, sexo, imc_ideal, glu_ideal, a1c_ideal, prev_soob, tasa_d, "diabetes")
        p_o_ideal = riesgo_base(edad, sexo, imc_ideal, glu_ideal, a1c_ideal, prev_soob, tasa_d, "obesidad")
        self.results_panel.plot_reference(p_d_shown, p_o_shown, p_d_ideal, p_o_ideal)

        prev_soob_txt = "-" if pd.isna(prev_soob) else f"{prev_soob:.3f}"
        tasa_d_txt = "-" if pd.isna(tasa_d) else f"{tasa_d:.4f}"
        pob_val = pri["pob_total"]; pob_txt = "-" if pd.isna(pob_val) else f"{int(pob_val):,}"

        explain = (
            f"• Datos personales: Sexo={self.cmb_sexo.currentText()}, Edad={int(edad)} años, "
            f"IMC={imc:.1f} kg/m², Glucosa={glu:.0f} mg/dL"
            + (f", HbA1c={a1c:.1f}%" if not np.isnan(a1c) else "")
            + f", ({'ayunas' if fasting else 'no ayunas'}).\n"
            f"• Estilo de vida/antecedentes: Act.física={life['act_fisica']}, Frutas/verduras={life['frutas']}, "
            f"Med.HTA={life['med_hta']}, Glucosa alta previa={life['glu_previa']}, Familia={life['fam_dm']}.\n"
            f"• Municipio {mun} ({dep_label}): SO+OB={prev_soob_txt if prev_soob_txt!='-' else 's/d'}, "
            f"Tasa de diabetes={tasa_d_txt if tasa_d_txt!='-' else 's/d'}, Población={pob_txt if pob_txt!='-' else 's/d'}.\n"
            f"• Clasificación BAJO/MEDIO/ALTO con cortes fijos: 0–33% / 33–66% / ≥66% (p33={p33_d:.2f}, p66={p66_d:.2f}). "
            f"No es diagnóstico."
        )
        self.results_panel.set_explanation(explain)

        triggered = False
        try:
            ses_id = self.dal.create_session({
                "ts": datetime.datetime.now().isoformat(timespec="seconds"),
                "departamento": dep_label, "municipio": mun, "sexo": sexo,
                "edad": None if np.isnan(edad) else int(round(edad)),
                "peso_kg": None if np.isnan(peso_kg) else float(peso_kg),
                "estatura_m": None if np.isnan(est_m) else float(est_m),
                "imc": None if np.isnan(imc) else float(imc),
                "glucosa": None if np.isnan(glu) else float(glu),
                "hba1c": None if np.isnan(a1c) else float(a1c),
            })

            pred_id = self.dal.append_prediction(sesion_id=ses_id, pred={
                "riesgo_diabetes": float(p_d_shown), "clase_diabetes": clase_d,
                "riesgo_obesidad": float(p_o_shown), "clase_obesidad": clase_o,
                "prev_soob": None if pd.isna(prev_soob) else float(prev_soob),
                "tasa_diabetes": None if pd.isna(tasa_d) else float(tasa_d),
                "pob_total": None if pd.isna(pri["pob_total"]) else int(round(pri["pob_total"]))},
            )

            self.dal.append_feature_vector(sesion_id=ses_id, fv={
                "inputs": {
                    "sexo": sexo, "edad": edad, "peso_kg": None, "estatura_m": None, "imc": float(imc),
                    "glucosa": float(glu), "hba1c": (None if np.isnan(a1c) else float(a1c)), "fasting": fasting
                },
                "life": life,
                "priors": pri,
                "model_names": self.models["names"],
                "p_crudo": {"diabetes": p_d_model, "obesidad": p_o_model, "ob_blend": p_o_blend},
                "p_ajustado": {"diabetes": p_d_adj, "obesidad": p_o_adj},
                "p_mostrado": {"diabetes": p_d_shown, "obesidad": p_o_shown},
                "bands_effective": {"diabetes": [p33_d, p66_d], "obesidad": [p33_o, p66_o]},
            })

            self.dal.log_event("INFO", "Predicción guardada", {
                "sesion_id": ses_id, "pred_id": pred_id,
                "dep": dep_label, "mun": mun, "clases": {"diabetes": clase_d, "obesidad": clase_o}
            })

            pri_chat = dict(pri)
            pri_chat["departamento_label"] = dep_label
            pri_chat["municipio_label"] = mun
            bands_effective = {"diabetes": [p33_d, p66_d], "obesidad": [p33_o, p66_o]}

            ctx_chat = {
                "inputs": {
                    "sexo": sexo, "edad": edad, "imc": float(imc), "glucosa": float(glu),
                    "hba1c": (None if np.isnan(a1c) else float(a1c)), "ayunas": fasting
                },
                "life": life,
                "priors": pri_chat,
                "results": {
                    "p_diabetes": p_d_shown, "p_obesidad": p_o_shown,
                    "clase_diabetes": clase_d, "clase_obesidad": clase_o
                },
                "calc": {
                    "model_names": self.models["names"],
                    "p_crudo": {"diabetes": p_d_model, "obesidad": p_o_model, "ob_blend": p_o_blend},
                    "p_ajustado": {"diabetes": p_d_adj, "obesidad": p_o_adj},
                    "p_mostrado": {"diabetes": p_d_shown, "obesidad": p_o_shown},
                },
                "bands_effective": bands_effective,
                "policy": self.policy,
            }
            self.chat.reset_with_session(sesion_id=ses_id, ctx=ctx_chat)

            try:
                out = self.dal.export_session_to_outbox(sesion_id=ses_id, actor="ui-calc")
                try:
                    self.dal.log_event("INFO", "Export a outbox OK", {
                        "sesion_id": ses_id, "outbox_id": out.get("id"),
                        "status": out.get("status"), "sig": out.get("sig_prefix")
                    })
                except Exception:
                    pass
            except Exception as ex_exp:
                try:
                    self.dal.log_event("ERROR", f"Export a outbox falló: {ex_exp}", {"sesion_id": ses_id})
                except Exception:
                    pass

            try:
                thr = int(os.getenv("VITALIA_AUTOTRAIN_THRESHOLD", "5"))
                triggered = register_prediction_event_and_maybe_autotrain(threshold=max(1, thr))
                if triggered:
                    self.chat.chat_print("assistant", "Inicié un ciclo de autoentrenamiento en segundo plano.")
                self._refresh_autotrain_visual()
            except Exception as ex_at:
                try: self.dal.log_event("ERROR", f"Fallo al registrar autoentrenamiento: {ex_at}", {"sesion_id": ses_id})
                except Exception: pass

        except Exception as ex:
            try: self.dal.log_event("ERROR", f"Persistencia falló: {ex}", {})
            except Exception: pass
            QMessageBox.critical(self, "Error", f"Ocurrió un error al guardar: {ex}")

        if self.chk_trace.isChecked():
            lines = []
            lines.append("========== VITALIA TRACE ==========")
            lines.append(f"TS: {datetime.datetime.now().isoformat(timespec='seconds')}")
            lines.append(f"Ubicación: {dep_label} / {mun}")
            lines.append(f"Sexo={sexo} | Edad={edad:.1f} | IMC={imc:.2f}")
            lines.append(f"Glucosa={glu:.1f} mg/dL | HbA1c={a1c if not np.isnan(a1c) else 'nan'} % | Ayunas={fasting}")
            lines.append(f"MSPAS priors -> prev_SO+OB={prev_soob if not np.isnan(prev_soob) else 'nan'}, "
                         f"tasa_diabetes={tasa_d if not np.isnan(tasa_d) else 'nan'}, pob_total={pob_txt}")
            lines.append(f"Modelos -> Diabetes={self.models['names']['diabetes'] or 'base'}, "
                         f"Obesidad={self.models['names']['obesidad'] or 'base'}")
            lines.append("--- Probabilidades crudas ---")
            lines.append(f"  Diabetes(model): {p_d_model:.6f}")
            lines.append(f"  Obesidad(model): {p_o_model:.6f} | base: {p_o_base:.6f} | blend70/30={p_o_blend:.6f} | piso_prev={piso_prev:.6f}")
            lines.append("--- Estilo de vida ---")
            lines.append(f"  act_fisica={life['act_fisica']} | frutas={life['frutas']} | med_hta={life['med_hta']} "
                         f"| glu_previa={life['glu_previa']} | fam_dm={life['fam_dm']}")
            lines.append("--- Ajustes (logit) DIABETES ---")
            lines.extend([f"  {s}" for s in lines_d])
            lines.append("--- Ajustes (logit) OBESIDAD ---")
            lines.extend([f"  {s}" for s in lines_o])
            lines.append("--- Bandas fijas UI ---")
            lines.append(f"  Diabetes p33={p33_d:.3f}, p66={p66_d:.3f} | Obesidad p33={p33_o:.3f}, p66={p66_o:.3f}")
            lines.append("--- Resultado mostrado ---")
            lines.append(f"  Diabetes shown={p_d_shown:.6f} ({p_d_shown*100:.2f}%) -> clase={clase_d}")
            lines.append(f"  Obesidad shown={p_o_shown:.6f} ({p_o_shown*100:.2f}%) -> clase={clase_o}")
            st = self._read_state_json(); lines.append("--- AUTOTRAIN STATE ---")
            if st: lines.append(json.dumps(st, ensure_ascii=False, indent=2))
            else: lines.append("(sin estado aún)")
            if triggered: lines.append("(autoentrenamiento DISPARADO por este cálculo)")
            lines.append("--- AUTOTRAIN LOG (tail) ---")
            lines.extend(self._tail_autotrain_log(max_lines=60))
            lines.append("===================================")
            msg = "\n".join(lines)
            print(msg)
            try: self.dal.log_event("INFO", msg, {})
            except Exception: pass

        self.chat.chat_print(
            "assistant",
            f"Resultados: Diabetes {p_d_shown*100:.1f}% ({clase_d}) | Obesidad {p_o_shown*100:.1f}% ({clase_o})."
        )

    def closeEvent(self, event):
        try:
            reset_prediction_counter_on_exit(always=True)
            self.chat.chat_print("assistant", "Cerrando: contador de autoentrenamiento reiniciado.")
            self._refresh_autotrain_visual()
        except Exception as e:
            try: self.dal.log_event("ERROR", f"Reset de contador al cerrar falló: {e}", {})
            except Exception: pass
        event.accept()


def main():
    app = QApplication(sys.argv)
    # === ICONO A NIVEL DE APLICACIÓN ===
    ico_path = Path("assets/app.ico")
    if ico_path.exists():
        app.setWindowIcon(QIcon(str(ico_path)))

    app.aboutToQuit.connect(lambda: reset_prediction_counter_on_exit(always=True))
    win = VitalIAWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
