# src/vitalia_core.py
from __future__ import annotations

import os
import sys
import sqlite3
import datetime
import json
import subprocess
from pathlib import Path
from typing import Tuple, Dict, Any, Optional

import numpy as np
import pandas as pd
import joblib

# --- ENV & DAL ---
from dotenv import load_dotenv
load_dotenv()
try:
    from VitalIA.src.db.selector_dal import get_dal 
except Exception:  
    from src.db.selector_dal import get_dal         

DAL = get_dal()  

# -------------------- Paths (compartidos) --------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PROC_DIR = DATA_DIR / "procesado"
DB_PATH = DATA_DIR / "vitalia.db"
BASE_PARQUET = PROC_DIR / "base_municipal.parquet"

# Nuevo estándar en español
MODELOS_DIR = ROOT / "modelos"
LEGACY_MODELS_DIR = ROOT / "models"

DOCS_DIR = ROOT / "docs"
POLICY_PATH = DOCS_DIR / "policy_thresholds.json"
DEPTOS_JSON = ROOT / "assets" / "maps" / "deptos.json"
MUNIS_JSON = ROOT / "assets" / "maps" / "munis.json"

# Estado/autoentrenamiento
STATE_DIR = DATA_DIR / "estado"
STATE_FILE = STATE_DIR / "autotrain_state.json"
AUTOTRAIN_LOCK = STATE_DIR / "autotrain.lock"
AUTOTRAIN_LOG = STATE_DIR / "autotrain.log"

# -------------------- Helpers de tiempo (LOCAL+UTC internos) --------------------
def now_local_iso(seconds: bool = True) -> str:
    """Hora local en ISO-8601 (por defecto con segundos)."""
    return datetime.datetime.now().isoformat(timespec="seconds" if seconds else None)

def now_utc_iso(seconds: bool = True) -> str:
    """UTC en ISO-8601 (solo para campos internos si los necesitáramos)."""
    return datetime.datetime.utcnow().isoformat(timespec="seconds" if seconds else None)

# -------------------- Infra / DB --------------------
def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    MODELOS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    STATE_DIR.mkdir(parents=True, exist_ok=True)

def connect_db() -> sqlite3.Connection:
    """
    [LEGADO - SOLO PARA COMPATIBILIDAD]
    Antes creábamos una BD SQLite local aquí. Lo mantenemos por si algún
    código viejo lo invoca, pero en la app ahora usamos el DAL.
    """
    ensure_dirs()
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute(
        """CREATE TABLE IF NOT EXISTS sesiones (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL,
            departamento TEXT, municipio TEXT, sexo TEXT, edad INTEGER,
            peso_kg REAL, estatura_m REAL, imc REAL, glucosa REAL, hba1c REAL
        )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS predicciones (
            id INTEGER PRIMARY KEY AUTOINCREMENT, sesion_id INTEGER,
            riesgo_diabetes REAL, clase_diabetes TEXT,
            riesgo_obesidad REAL, clase_obesidad TEXT,
            prev_soob REAL, tasa_diabetes REAL, pob_total INTEGER, modelo_usado TEXT,
            explicacion TEXT,
            FOREIGN KEY(sesion_id) REFERENCES sesiones(id)
        )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, nivel TEXT, mensaje TEXT
        )"""
    )
    conn.commit()
    return conn

def db_log(level: str, message: str, meta: dict | None = None) -> None:
    """
    Log unificado hacia la tabla event_logs vía DAL (SQLite u otro adaptador).
    """
    try:
        DAL.log_event(level, message, meta or {})
    except Exception:
        # No romper UX por logging
        pass

def log(_conn: sqlite3.Connection, nivel: str, mensaje: str) -> None:
    """
    [LEGADO] Compatibilidad con llamadas anteriores: enruta al DAL.
    El parámetro _conn se ignora.
    """
    db_log(nivel, mensaje, None)

# -------------------- Estado / Autoentrenamiento --------------------
def _load_state() -> dict:
    ensure_dirs()
    if STATE_FILE.exists():
        try:
            st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            st = {}
    else:
        st = {}
    # defaults + compat (sólo LOCAL)
    st.setdefault("predictions_since_train", 0)
    st.pop("last_train_utc", None)  
    st.setdefault("last_train_local", None)
    st.setdefault("last_start_local", None)
    st.setdefault("autotrain_in_progress", False)
    st.setdefault("runs_total", 0)
    st.setdefault("autotrain_pid", None)
    st.setdefault("last_spawn_try_local", None)  
    return st

def _save_state(st: dict) -> None:
    ensure_dirs()
    STATE_FILE.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")

def reset_prediction_counter_on_exit(always: bool = True) -> None:
    """
    Resetea el contador de predicciones cuando se cierra la app.
    Por defecto lo hace SIEMPRE. Si prefieres no tocarlo durante entrenamientos,
    llama con always=False y sólo reseteará si no hay entrenamiento en curso.
    """
    st = _load_state()
    if always or not st.get("autotrain_in_progress"):
        st["predictions_since_train"] = 0
        _save_state(st)
        db_log("INFO", "Reset de contador de predicciones por cierre de app (hora local).", {
            "ts_local": now_local_iso()
        })

def _lock_is_stale(path: Path, ttl_minutes: int) -> bool:
    try:
        mtime = datetime.datetime.fromtimestamp(path.stat().st_mtime)
        return (datetime.datetime.now() - mtime) > datetime.timedelta(minutes=ttl_minutes)
    except Exception:
        return False

def _cooldown_ok(st: dict) -> bool:
    """
    Evita relanzar procesos en bucle si el hijo falla muy rápido.
    Control con VITALIA_AUTOTRAIN_COOLDOWN_S (default 30 s).
    """
    cool_s = int(os.getenv("VITALIA_AUTOTRAIN_COOLDOWN_S", "30"))
    last = st.get("last_spawn_try_local")
    if not last:
        return True
    try:
        t_last = datetime.datetime.fromisoformat(last)
        return (datetime.datetime.now() - t_last).total_seconds() >= cool_s
    except Exception:
        return True

def register_prediction_event_and_maybe_autotrain(threshold: int = 5) -> bool:
    """
    Incrementa contador de predicciones y, si alcanza 'threshold', dispara autoentrenamiento.
    Retorna True si se disparó el autoentrenamiento.
    Anti-duplicación: si hay lock vigente o cooldown, NO lanza otro.
    """
    st = _load_state()
    st["predictions_since_train"] = int(st.get("predictions_since_train", 0)) + 1
    _save_state(st)

    # Si ya hay proceso en curso o lock presente
    ttl_min = int(os.getenv("VITALIA_AUTOTRAIN_LOCK_TTL_MIN", "45"))
    if st.get("autotrain_in_progress"):
        db_log("INFO", "Autoentrenamiento omitido: flag in_progress activo.", {"ts_local": now_local_iso()})
        return False
    if AUTOTRAIN_LOCK.exists() and not _lock_is_stale(AUTOTRAIN_LOCK, ttl_min):
        db_log("INFO", "Autoentrenamiento omitido: lock presente.", {"ts_local": now_local_iso()})
        return False

    # Rate-limit / cooldown
    if not _cooldown_ok(st):
        db_log("INFO", "Autoentrenamiento omitido por cooldown reciente.", {"ts_local": now_local_iso()})
        return False

    if st["predictions_since_train"] >= max(1, int(threshold)):
        db_log(
            "INFO",
            f"Umbral alcanzado ({st['predictions_since_train']} ≥ {threshold}). Disparando autoentrenamiento...",
            {"autotrain_log": str(AUTOTRAIN_LOG), "ts_local": now_local_iso()},
        )
        try:
            return _spawn_autotrain_process() 
        except Exception as ex:
            db_log("ERROR", f"No se pudo iniciar el autoentrenamiento: {ex}", {})
            return False
    return False

def _spawn_autotrain_process() -> bool:
    """
    Lanza un proceso separado que ejecuta ESTE MISMO MÓDULO con --run-autotrain.
    Diseñado para .exe offline (usa el mismo intérprete) y sin abrir consola en Windows.
    Usa hora LOCAL en lock y encabezado del log. Limpia lock obsoleto.
    """
    ensure_dirs()

    # Limpieza de lock obsoleto
    ttl_min = int(os.getenv("VITALIA_AUTOTRAIN_LOCK_TTL_MIN", "45"))
    if AUTOTRAIN_LOCK.exists() and _lock_is_stale(AUTOTRAIN_LOCK, ttl_min):
        try:
            AUTOTRAIN_LOCK.unlink(missing_ok=True)
            db_log("INFO", f"Se eliminó lock obsoleto (> {ttl_min} min).", {})
        except Exception:
            pass

    if AUTOTRAIN_LOCK.exists():
        db_log("INFO", "Autoentrenamiento: lock presente, no se inicia otro.", {})
        return False

    # Crear lock con payload informativo (hora local)
    lock_payload = {
        "created_local": now_local_iso(),
        "pid": os.getpid(),
        "note": "Lock para prevenir autoentrenamientos concurrentes."
    }
    AUTOTRAIN_LOCK.write_text(json.dumps(lock_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Comando: ejecutar este mismo módulo con el flag --run-autotrain
    py_exec = sys.executable
    if os.name == "nt":
        pyw = Path(sys.executable).with_name("pythonw.exe")
        if pyw.exists():
            py_exec = str(pyw)

    cmd = [py_exec, "-m", "src.vitalia_core", "--run-autotrain"]

    creationflags = 0
    start_new_session = False
    startupinfo = None
    if os.name == "nt":
        CREATE_NO_WINDOW = 0x08000000
        creationflags = CREATE_NO_WINDOW
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = 0 
        startupinfo = si
    else:
        start_new_session = True

    env = dict(os.environ)
    env["VITALIA_NO_PARALLEL"] = env.get("VITALIA_NO_PARALLEL", "1")
    env["PYTHONUNBUFFERED"] = "1"

    with open(AUTOTRAIN_LOG, "a", encoding="utf-8") as logf:
        logf.write(f"\n\n=== AutoTrain start (LOCAL) @ {now_local_iso()} ===\n")
        logf.flush()
        try:
            st = _load_state()
            st["autotrain_in_progress"] = True
            st["last_start_local"] = now_local_iso()
            st["autotrain_pid"] = None
            st["last_spawn_try_local"] = now_local_iso()
            _save_state(st)

            proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                stdout=logf,
                stderr=logf,
                creationflags=creationflags,
                start_new_session=start_new_session,
                startupinfo=startupinfo,
                shell=False,
                env=env, 
            )

            if proc and proc.pid:
                st = _load_state()
                st["autotrain_pid"] = int(proc.pid)
                _save_state(st)

            db_log("INFO", "Autoentrenamiento lanzado en segundo plano.",
                   {"cmd": cmd, "cwd": str(ROOT), "pid": st.get("autotrain_pid")})
            return True
        except Exception as ex: 
            db_log("ERROR", f"Fallo al iniciar proceso de autoentrenamiento: {ex}", {})
            try:
                AUTOTRAIN_LOCK.unlink(missing_ok=True)
            except Exception:
                pass
            st = _load_state()
            st["autotrain_in_progress"] = False
            _save_state(st)
            return False

def _finalize_autotrain_success() -> None:
    st = _load_state()
    st["predictions_since_train"] = 0
    st["last_train_local"] = now_local_iso()
    st["autotrain_in_progress"] = False
    st["runs_total"] = int(st.get("runs_total", 0)) + 1
    st["last_start_local"] = None
    st["autotrain_pid"] = None
    _save_state(st)
    try:
        AUTOTRAIN_LOCK.unlink(missing_ok=True)
    except Exception:
        pass
    db_log("INFO", "Autoentrenamiento finalizado OK (hora local).", st)

def _finalize_autotrain_fail(msg: str) -> None:
    st = _load_state()
    st["autotrain_in_progress"] = False
    st["autotrain_pid"] = None
    _save_state(st)
    try:
        AUTOTRAIN_LOCK.unlink(missing_ok=True)
    except Exception:
        pass
    db_log("ERROR", f"Autoentrenamiento falló (hora local): {msg}", {
        "ts_local": now_local_iso(), **st
    })

# -------------------- Utils texto --------------------
def strip_accents_upper(s: str) -> str:
    """
    Normaliza a MAYÚSCULAS sin acentos, reemplazando ñ->n y limpiando símbolos.
    """
    import unicodedata, re
    if s is None:
        return ""
    s = str(s)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.replace("ñ", "n").replace("Ñ", "N")
    s = re.sub(r"[^\w\s-]", " ", s).upper()
    s = re.sub(r"\s+", " ", s).strip()
    return s

# -------------------- Priors / catálogo --------------------
def load_priors_recent() -> pd.DataFrame:
    """
    Carga base_municipal y toma el ÚLTIMO año por municipio,
    con preferencia por:
      1) VITALIA_PRIORS_YEAR (si existe en la base),
      2) max(anio) <= año actual,
      3) si no hay (todo es futuro), usa el max(anio) disponible.
    """
    if not BASE_PARQUET.exists():
        raise FileNotFoundError("No existe base_municipal.parquet. Ejecuta src/preparacion_datos_mspas.py")

    df = pd.read_parquet(BASE_PARQUET)

    # Normaliza tipos
    for c in ["dep_key", "mun_key", "key"]:
        if c in df.columns:
            df[c] = df[c].astype(str)

    # --- elegir año preferido ---
    year_env = os.getenv("VITALIA_PRIORS_YEAR", "").strip()
    now_year = datetime.datetime.now().year

    if year_env.isdigit():
        year_pref = int(year_env)
        if (df["anio"] == year_pref).any():
            df = df[df["anio"] == year_pref].copy()
        else:
            # si el año exacto no existe, preferir <= año_pref; si nada, usar el más cercano por debajo; si nada, usar max
            cand = df[df["anio"] <= year_pref]["anio"].max()
            if pd.isna(cand):
                cand = df["anio"].max()
            df = df[df["anio"] == cand].copy()
    else:
        # por defecto: max <= año actual; si nada, usar max global
        cand = df[df["anio"] <= now_year]["anio"].max()
        if pd.isna(cand):
            cand = df["anio"].max()
        df = df[df["anio"] == cand].copy()

    # Colapsar por municipio en el año elegido (ya es 1 año)
    pri = (
        df.sort_values(["dep_key", "mun_key", "key"])
          .groupby(["dep_key", "mun_key", "key", "departamento", "municipio"], as_index=False)
          .agg({
              "prev_soob": "last",
              "tasa_diabetes": "last",
              "pob_total": "last",
              "pob_h": "last",
              "pob_m": "last",
          })
    )

    # Ambigüedades por mun_key
    counts = pri.groupby("mun_key")["key"].nunique().reset_index(name="keys_n")
    pri = pri.merge(counts, on="mun_key", how="left")
    for c in ["dep_key", "mun_key", "key"]:
        pri[c] = pri[c].astype(str)
    return pri

def load_geo_index() -> Tuple[list[tuple[str, str]], dict[str, list[str]], dict[str, str]]:
    """
    Extrae índice de deptos/munis desde los TopoJSON y entrega:
    - lista de (dep_id, dep_label)
    - mapping dep_id -> [municipios label]
    - mapping dep_id -> dep_label
    """
    with open(DEPTOS_JSON, "r", encoding="utf-8") as f:
        topo_dep = json.load(f)
    with open(MUNIS_JSON, "r", encoding="utf-8") as f:
        topo_mun = json.load(f)

    obj_dep = topo_dep["objects"][list(topo_dep["objects"].keys())[0]]
    obj_mun = topo_mun["objects"][list(topo_mun["objects"].keys())[0]]

    deps: list[tuple[str, str]] = []
    dep_id_to_label: dict[str, str] = {}
    for g in obj_dep["geometries"]:
        props = g.get("properties", {})
        dep_id = str(props.get("id", ""))
        dep_nm = str(props.get("Departamento", dep_id))
        deps.append((dep_id, dep_nm))
        dep_id_to_label[dep_id] = dep_nm

    munis_by_dep: dict[str, list[str]] = {}
    for g in obj_mun["geometries"]:
        p = g.get("properties", {})
        dep_id = str(p.get("id_depto", ""))
        muni = str(p.get("Municipio") or p.get("municipio") or "").strip()
        if muni:
            munis_by_dep.setdefault(dep_id, []).append(muni)

    deps.sort(key=lambda x: x[1].upper())
    for k in munis_by_dep:
        munis_by_dep[k] = sorted(list(set(munis_by_dep[k])), key=lambda s: s.upper())

    return deps, munis_by_dep, dep_id_to_label

def assemble_priors(dep: str, mun: str, pri: pd.DataFrame) -> Dict[str, float]:
    """
    Selecciona los priors (prev_soob, tasa_diabetes, poblaciones) para un (dep, mun) dados.
    Orden de búsqueda:
      1) Match exacto por key (DEP|MUN).
      2) Fallback por mun_key cuando el municipio no es ambiguo (keys_n==1).
      3) Si hay múltiples, elige el de mayor población.
      4) Si sigue faltando algo, promedia a nivel DEPARTAMENTO (solo para completar NaN).
    """
    dep_key = strip_accents_upper(dep)
    mun_key = strip_accents_upper(mun)
    key = f"{dep_key}|{mun_key}"

    row = pri[pri["key"] == key]
    if len(row) == 0:
        # muni no ambiguo
        row = pri[(pri["mun_key"] == mun_key) & (pri["keys_n"] == 1)]
    if len(row) == 0:
        # escoger el de mayor población dentro del mismo mun_key
        cand = pri[pri["mun_key"] == mun_key]
        if len(cand) > 0:
            row = cand.sort_values("pob_total", ascending=False).head(1)

    if len(row) == 0:
        return {"prev_soob": np.nan, "tasa_diabetes": np.nan, "pob_total": np.nan, "pob_h": np.nan, "pob_m": np.nan}

    r = row.iloc[-1].copy()

    # Completar con promedio departamental si hay NaN puntuales
    dep_fb = (
        pri[pri["dep_key"] == dep_key]
        .agg({
            "prev_soob": "mean",
            "tasa_diabetes": "mean",
            "pob_total": "sum",
            "pob_h": "sum",
            "pob_m": "sum",
        })
    )
    if isinstance(dep_fb, pd.Series) and dep_fb.size > 0:
        if pd.isna(r.get("prev_soob", np.nan)) and not pd.isna(dep_fb.get("prev_soob", np.nan)):
            r["prev_soob"] = float(dep_fb["prev_soob"])
        if pd.isna(r.get("tasa_diabetes", np.nan)) and not pd.isna(dep_fb.get("tasa_diabetes", np.nan)):
            r["tasa_diabetes"] = float(dep_fb["tasa_diabetes"])
        for c in ["pob_total", "pob_h", "pob_m"]:
            if pd.isna(r.get(c, np.nan)) and not pd.isna(dep_fb.get(c, np.nan)):
                r[c] = float(dep_fb[c])

    return {
        "prev_soob": float(r.get("prev_soob", np.nan)),
        "tasa_diabetes": float(r.get("tasa_diabetes", np.nan)),
        "pob_total": float(r.get("pob_total", np.nan)),
        "pob_h": float(r.get("pob_h", np.nan)),
        "pob_m": float(r.get("pob_m", np.nan)),
    }

# -------------------- Policy / thresholds --------------------
DEFAULT_POLICY = {
    # Bandas absolutas 
    "bands_abs": {
        "diabetes":  {"p33": 0.33, "p66": 0.66},
        "obesidad":  {"p33": 0.33, "p66": 0.66},
    },
    "floors": {"prediabetes": 0.00, "diabetes": 0.00},
    "context_weights": {
        "fasting": {"diabetes_no": -0.25, "diabetes_yes": 0.0, "obesidad_no": 0.0, "obesidad_yes": 0.0},
        "act_fisica": {"yes": {"diabetes": -0.15, "obesidad": -0.10}, "no": {"diabetes": 0.10, "obesidad": 0.08}},
        "frutas": {"daily": {"diabetes": -0.10, "obesidad": -0.12}, "not_daily": {"diabetes": 0.06, "obesidad": 0.08}},
        "med_hta": {"yes": {"diabetes": -0.05, "obesidad": -0.03}, "no": {"diabetes": 0.03, "obesidad": 0.02}},
        "glu_previa": {"yes": 0.22, "no": 0.0},
        "fam_dm": {"none": 0.0, "relatives": 0.10, "first_degree": 0.25}
    }
}

def _algo_from_model_name(name: str) -> Optional[str]:
    if not name:
        return None
    n = name.lower()
    if "xgboost" in n or "xgb" in n:
        return "xgb"
    if "logistic" in n or "logreg" in n or "logisticregression" in n:
        return "logreg"
    return None

def _calib_suffix_from_display(name: str) -> Optional[str]:
    """Devuelve 'cal_isotonic' | 'cal_sigmoid' si el nombre legible lo sugiere."""
    if not name:
        return None
    n = name.lower()
    if "isotonic" in n:
        return "cal_isotonic"
    if "sigmoid" in n or "platt" in n:
        return "cal_sigmoid"
    return None

def load_thresholds_for(target: str, model_display_name: str) -> Optional[dict]:
    """
    Carga thresholds guardados por target y algoritmo/variante (incluye calibrados si aplica).
    Fallback a archivo sin calibración si no existe el específico.
    """
    algo = _algo_from_model_name(model_display_name) or "logreg"
    cal = _calib_suffix_from_display(model_display_name)  

    candidates = []
    if cal:
        candidates.append(DOCS_DIR / f"thresholds_{target}_{algo}_{cal}.json")
    candidates.append(DOCS_DIR / f"thresholds_{target}_{algo}.json")

    for path in candidates:
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                continue
    return None

def _deep_update(base: dict, extra: dict) -> dict:
    out = dict(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out

def _sanitize_policy_percentiles(pol: dict) -> dict:
    """
    Limpia estructuras que podrían venir 'malas' desde DB (p33/p66=0 o inválidos).
    Si encuentra valores inválidos, los elimina para que no sobreescriban a los buenos.
    """
    def _clean_block(block: dict) -> dict:
        b = dict(block or {})
        p33 = b.get("p33", None); p66 = b.get("p66", None)
        try:
            if p33 is not None: p33 = float(p33)
            if p66 is not None: p66 = float(p66)
        except Exception:
            b.pop("p33", None); b.pop("p66", None); return b

        if p33 is None or p66 is None:
            return b
        if not (0.01 <= p33 < p66 <= 1.00 and (p66 - p33) >= 0.03):
            b.pop("p33", None); b.pop("p66", None)
        return b

    cleaned = dict(pol or {})
    if "bands_abs" in cleaned:
        ba = dict(cleaned["bands_abs"] or {})
        if "diabetes" in ba:  ba["diabetes"]  = _clean_block(ba.get("diabetes"))
        if "obesidad" in ba:  ba["obesidad"]  = _clean_block(ba.get("obesidad"))
        cleaned["bands_abs"] = ba
    if "diabetes" in cleaned: cleaned["diabetes"] = _clean_block(cleaned.get("diabetes"))
    if "obesidad" in cleaned: cleaned["obesidad"] = _clean_block(cleaned.get("obesidad"))
    return cleaned

def load_policy() -> dict:
    if POLICY_PATH.exists():
        try:
            with open(POLICY_PATH, "r", encoding="utf-8") as f:
                user_pol = json.load(f)
            return _deep_update(DEFAULT_POLICY.copy(), user_pol)
        except Exception:
            pass
    return DEFAULT_POLICY.copy()

def load_policy_from_db_fallback_json() -> dict:
    """
    Carga policy desde DB si existe ('policy_thresholds'), fusionando sobre DEFAULT_POLICY.
    Si la fila en DB tiene valores inválidos (p33/p66=0), se ignoran.
    Si falla, cae al JSON local (policy_thresholds.json) o DEFAULT_POLICY.
    """
    pol = load_policy()  
    try:
        db_pol = DAL.get_policy_thresholds()
        if db_pol:
            db_pol = _sanitize_policy_percentiles(db_pol)
            pol = _deep_update(pol, db_pol)
    except Exception:
        pass
    return pol

def get_effective_bands(target: str, policy: dict, model_thresholds: Optional[dict]) -> tuple[float, float]:
    # 1) Preferir bandas absolutas para mostrar al usuario
    abs_block = (policy.get("bands_abs") or {}).get(target) or {}
    if "p33" in abs_block and "p66" in abs_block:
        return float(abs_block["p33"]), float(abs_block["p66"])

    pol_t = (policy.get(target) or {})
    if "p33" in pol_t and "p66" in pol_t:
        p33, p66 = float(pol_t["p33"]), float(pol_t["p66"])
        if 0.01 <= p33 < p66 <= 1.00 and (p66 - p33) >= 0.03:
            return p33, p66

    # 2) Intentar con percentiles del modelo 
    mb = (model_thresholds or {}).get("decision_thresholds", {}).get("bands") or model_thresholds or {}
    if "p33" in mb and "p66" in mb:
        p33, p66 = float(mb["p33"]), float(mb["p66"])
        if 0.01 <= p33 < p66 <= 1.00 and (p66 - p33) >= 0.03:
            return p33, p66

    # 3) Fallback seguro
    return 0.10, 0.20

def classify_hybrid(
    p: float,
    target: str,
    bands_model: Optional[dict],
    has_prediabetes: bool,
    has_diabetes_criteria: bool,
    policy: dict,
) -> tuple[str, float]:
    """
    Aplica pisos clínicos y devuelve (clase, p_efectiva mostrándose).
    """
    p_floor = 0.0
    if has_diabetes_criteria:
        p_floor = max(p_floor, float(policy.get("floors", {}).get("diabetes", 0.25)))
    elif has_prediabetes:
        p_floor = max(p_floor, float(policy.get("floors", {}).get("prediabetes", 0.08)))

    p33_abs, p66_abs = get_effective_bands(target, policy, {"bands": bands_model} if bands_model else None)

    p_eff = max(p, p_floor)
    if has_diabetes_criteria:
        cls = "ALTO"
    elif has_prediabetes and p_eff < p66_abs:
        cls = "MEDIO"
    else:
        cls = "BAJO" if p_eff < p33_abs else ("MEDIO" if p_eff < p66_abs else "ALTO")
    return cls, p_eff

# -------------------- Modelo / utilidades --------------------
def riesgo_base(edad, sexo, imc, glucosa, hba1c, prev_soob, tasa_diabetes, target) -> float:
    """
    Score base (0–1) simple y estable para fallback y blends.
    """
    e = 0 if pd.isna(edad) else (max(18, min(90, edad)) - 18) / (90 - 18)
    imc_n = 0 if pd.isna(imc) else (max(18, min(45, imc)) - 18) / (45 - 18)
    glu = 0 if pd.isna(glucosa) else (max(70, min(200, glucosa)) - 70) / (200 - 70)
    a1c = 0 if pd.isna(hba1c) else (max(4.5, min(12.0, hba1c)) - 4.5) / (12.0 - 4.5)
    soob = 0 if pd.isna(prev_soob) else prev_soob
    td = 0 if pd.isna(tasa_diabetes) else tasa_diabetes
    if target == "diabetes":
        score = 0.30 * glu + 0.20 * a1c + 0.20 * imc_n + 0.15 * e + 0.10 * td + 0.05 * soob
        if isinstance(sexo, str) and sexo.upper().startswith("H"):
            score += 0.02
    else:
        score = 0.40 * imc_n + 0.20 * e + 0.25 * soob + 0.15 * glu
        if isinstance(sexo, str) and sexo.upper().startswith("M"):
            score += 0.02
    return float(max(0.0, min(1.0, score)))

HELP_TEXT = {
    "intro": (
        "Bienvenido a VitalIA. 1) Selecciona Depto/Municipio o usa el mapa. "
        "2) Sexo, Edad, Peso y Estatura (IMC se calcula), Glucosa, HbA1c. "
        "3) 'Calcular riesgo'. Predicciones combinan tus datos con estimaciones municipales. No es diagnóstico."
    )
}

# -------------------- Selector de variantes calibradas --------------------
def _path_exists(p: Path) -> bool:
    return p.exists()

def _pick_model_variant(target: str) -> tuple[Optional[Path], str]:
    """
    Selecciona el mejor modelo disponible, priorizando calibración:
    1) *_xgb_cal_isotonic  >  2) *_xgb_cal_sigmoid  >  3) *_xgb
    4) *_logreg_cal_isotonic > 5) *_logreg_cal_sigmoid > 6) *_logreg
    Busca primero en modelos/ y luego en models/ (legacy).
    Retorna (path, display_name).
    """
    def cand_for(base_dir: Path):
        return [
            (base_dir / f"model_{target}_xgb_cal_isotonic.joblib",    "XGBoost (Calibrated Isotonic)"),
            (base_dir / f"model_{target}_xgb_cal_sigmoid.joblib",     "XGBoost (Calibrated Sigmoid)"),
            (base_dir / f"model_{target}_xgb.joblib",                 "XGBoost"),
            (base_dir / f"model_{target}_logreg_cal_isotonic.joblib", "LogisticRegression (Calibrated Isotonic)"),
            (base_dir / f"model_{target}_logreg_cal_sigmoid.joblib",  "LogisticRegression (Calibrated Sigmoid)"),
            (base_dir / f"model_{target}_logreg.joblib",              "LogisticRegression"),
        ]

    for base in (MODELOS_DIR, LEGACY_MODELS_DIR):
        for p, name in cand_for(base):
            if _path_exists(p):
                return p, name
    return None, ""

def load_models() -> dict:
    """
    Carga el mejor modelo disponible por target (diabetes/obesidad) priorizando calibrados.
    Devuelve:
      {"diabetes": modelo, "obesidad": modelo, "names": {"diabetes": str, "obesidad": str}}
    """
    mdl = {"diabetes": None, "obesidad": None, "names": {"diabetes": "", "obesidad": ""}}
    try:
        for tgt in ("diabetes", "obesidad"):
            p, name = _pick_model_variant(tgt)
            if p is not None:
                mdl[tgt] = joblib.load(p)
                mdl["names"][tgt] = name
    except Exception as ex:
        db_log("ERROR", f"Falló load_models: {ex}", {})
    return mdl

def predict_with_model(model, row_df: pd.DataFrame) -> float:
    """
    Devuelve probabilidad (clip 0–1). Tolerante a modelos sin predict_proba.
    """
    try:
        proba = model.predict_proba(row_df)[:, 1][0]
        return float(np.clip(proba, 0.0, 1.0))
    except Exception:
        return float(np.clip(model.predict(row_df)[0], 0.0, 1.0))

# -------------------- Ajustes por contexto (ayunas + estilo de vida) --------------------
def _logit(p: float) -> float:
    p = float(np.clip(p, 1e-6, 1 - 1e-6))
    return np.log(p / (1 - p))

def _inv_logit(z: float) -> float:
    return 1 / (1 + np.exp(-z))

def adjust_with_context(
    target: str,
    p_raw: float,
    fasting: bool,
    life: dict[str, str],
    weights: Optional[dict] = None,
) -> tuple[float, list[str]]:
    """
    Ajusta p_raw en escala logit usando 'weights' (ver DEFAULT_POLICY['context_weights']).
    Retorna (p_ajustada, lista_detalle).
    """
    w = (weights or DEFAULT_POLICY.get("context_weights") or {})
    lines = []
    z = _logit(p_raw)
    dz = 0.0

    # A) Ayunas
    if target == "diabetes":
        dz_f = w.get("fasting", {}).get("diabetes_yes" if fasting else "diabetes_no", 0.0)
        dz += float(dz_f)
        lines.append(f"Ajuste ayunas (diabetes): {dz_f:+.2f} logit")
    else:
        dz_f = w.get("fasting", {}).get("obesidad_yes" if fasting else "obesidad_no", 0.0)
        dz += float(dz_f)
        lines.append(f"Ajuste ayunas (obesidad): {dz_f:+.2f} logit")

    # B) Estilo de vida
    act_key = "yes" if life.get("act_fisica", "No") == "Sí" else "no"
    dz_act = w.get("act_fisica", {}).get(act_key, {}).get(target, 0.0)
    dz += float(dz_act); lines.append(f"Actividad física: {dz_act:+.2f} logit")

    fr_key = "daily" if life.get("frutas", "No todos los días") == "Todos los días" else "not_daily"
    dz_fr = w.get("frutas", {}).get(fr_key, {}).get(target, 0.0)
    dz += float(dz_fr); lines.append(f"Frutas/verduras: {dz_fr:+.2f} logit")

    m_key = "yes" if life.get("med_hta", "No") == "Sí" else "no"
    dz_med = w.get("med_hta", {}).get(m_key, {}).get(target, 0.0)
    dz += float(dz_med); lines.append(f"Medicación HTA: {dz_med:+.2f} logit")

    g_key = "yes" if life.get("glu_previa", "No") == "Sí" else "no"
    dz_gp = w.get("glu_previa", {}).get(g_key, 0.0)
    dz += float(dz_gp); lines.append(f"Glucosa alta previa: {dz_gp:+.2f} logit")

    fam = life.get("fam_dm", "No")
    fam_key = "none" if fam == "No" else ("first_degree" if fam == "Padres/hermanos/hijos" else "relatives")
    dz_fam = w.get("fam_dm", {}).get(fam_key, 0.0)
    dz += float(dz_fam); lines.append(f"Familia con DM: {dz_fam:+.2f} logit")

    z_adj = z + dz
    p_adj = float(_inv_logit(z_adj))
    lines.append(f"Suma total ajuste: {dz:+.2f} logit → p={p_adj:.4f}")
    return p_adj, lines

# -------------------- Runner interno de autoentrenamiento --------------------
def _detect_module_name(nombre_es: str, nombre_legacy_en: str) -> str:
    """
    Devuelve el nombre de módulo a ejecutar (-m) según exista el archivo español o el legacy inglés.
    """
    es_path = ROOT / "src" / f"{nombre_es}.py"
    if es_path.exists():
        return f"src.{nombre_es}"
    return f"src.{nombre_legacy_en}"

def _run_autotrain_pipeline_main() -> int:
    """
    Ejecuta el pipeline de:
      1) entrenamiento supervisado (ambos targets),
      2) calibración (ambos targets),
      3) refresca modelos en disco.
    Lanza los subprocesos sin consola y redirige su salida a AUTOTRAIN_LOG.
    """
    ensure_dirs()
    db_log("INFO", "Autoentrenamiento: inicio del pipeline (hora local).",
           {"log_file": str(AUTOTRAIN_LOG), "ts_local": now_local_iso()})

    # --- helper local ---
    def _run_silent(argv: list[str]) -> None:
        py_exec = sys.executable
        if os.name == "nt":
            pyw = Path(sys.executable).with_name("pythonw.exe")
            if pyw.exists():
                py_exec = str(pyw)

        cmd = [py_exec] + argv  # argv ya contiene "-m", flags, etc.

        creationflags = 0
        startupinfo = None
        start_new_session = False
        if os.name == "nt":
            CREATE_NO_WINDOW = 0x08000000
            creationflags = CREATE_NO_WINDOW
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = 0 
            startupinfo = si
        else:
            start_new_session = True

        # ENV para hijos
        env = dict(os.environ)
        env["VITALIA_NO_PARALLEL"] = env.get("VITALIA_NO_PARALLEL", "1")
        env["PYTHONUNBUFFERED"] = "1"

        with open(AUTOTRAIN_LOG, "a", encoding="utf-8") as lf:
            lf.write(f"\n--- RUN @ {now_local_iso()} ---\n$ {' '.join(cmd)}\n")
            lf.flush()
            ret = subprocess.call(
                cmd,
                cwd=str(ROOT),
                stdout=lf,
                stderr=lf,
                shell=False,
                creationflags=creationflags,
                startupinfo=startupinfo,
                start_new_session=start_new_session,
                env=env,  
            )
        if ret != 0:
            raise subprocess.CalledProcessError(ret, cmd)

    try:
        # 1) Elegir algoritmo disponible
        try:
            import xgboost  
            algo = "xgb"
        except Exception:
            algo = "logreg"

        # 2) Entrenamiento (ambos targets)
        mod_entrenar = "src.entrenamiento_modelo"
        base_train = ["-m", mod_entrenar]
        for tgt in ("diabetes", "obesidad"):
            db_log("INFO", f"[AutoTrain] Entrenamiento base → {tgt} ({algo}) ...",
                   {"ts_local": now_local_iso()})
            _run_silent(base_train + ["--target", tgt, "--algo", algo, "--kfold", "5"])
            db_log("INFO", f"[AutoTrain] Entrenamiento base OK → {tgt} ({algo})",
                   {"ts_local": now_local_iso()})

        # 3) Calibración (ambos targets)
        mod_calibrar = _detect_module_name("calibracion", "calibration")
        base_cal = ["-m", mod_calibrar, "--algo", "auto", "--kfold", "5", "--bins", "12", "--update-policy"]
        for tgt in ("diabetes", "obesidad"):
            db_log("INFO", f"[AutoTrain] Calibración OOF → {tgt} (auto) ...",
                   {"ts_local": now_local_iso()})
            _run_silent(base_cal + ["--target", tgt])
            db_log("INFO", f"[AutoTrain] Calibración OK → {tgt} (modelos calibrados y thresholds actualizados)",
                   {"ts_local": now_local_iso()})

        # 4) Finalizar
        _finalize_autotrain_success()
        db_log("INFO", "[AutoTrain] Pipeline finalizado correctamente.",
               {"ts_local": now_local_iso()})
        return 0

    except subprocess.CalledProcessError as cpe:
        _finalize_autotrain_fail(f"Subproceso devolvió código {cpe.returncode}: {cpe}")
        return int(cpe.returncode or 1)
    except Exception as ex:
        _finalize_autotrain_fail(str(ex))
        return 1

# -------------------- __main__ --------------------
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-autotrain", action="store_true", help="Ejecuta el pipeline de autoentrenamiento.")
    args = ap.parse_args()
    if args.run_autotrain:
        sys.exit(_run_autotrain_pipeline_main())
    else:
        print("vitalia_core: utilidades centrales. Usa --run-autotrain para ejecutar el autoentrenamiento.")

UI_BANDS = [
    (0.00, 0.33, "BAJO",  "#2ecc71"),  # verde
    (0.33, 0.66, "MEDIO", "#f1c40f"),  # amarillo
    (0.66, 1.01, "ALTO",  "#e74c3c"),  # rojo
]

def classify_pct(p: float) -> tuple[str, str]:
    """p en [0,1] -> (etiqueta, color_hex) usando 0–33–66%."""
    p = max(0.0, min(1.0, float(p)))
    for lo, hi, lab, col in UI_BANDS:
        if lo <= p < hi:
            return lab, col
    return "BAJO", UI_BANDS[0][3]

