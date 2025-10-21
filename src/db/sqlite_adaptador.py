# src/db/sqlite_adaptador.py
from __future__ import annotations

import json
import sqlite3
import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv
load_dotenv()

ROOT = Path(__file__).resolve().parents[2]  
DATA_DIR = ROOT / "data"
DB_PATH  = DATA_DIR / "vitalia.db"
OUTBOX_DIR = DATA_DIR / "outbox"
DOCS_DIR = ROOT / "docs"
POLICY_JSON = DOCS_DIR / "policy_thresholds.json"


def _now_local_iso() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def _now_utc_iso() -> str:
    return datetime.datetime.utcnow().isoformat(timespec="seconds")


class SQLiteDAL:
    """
    DAL mínimo y sólido para modo offline (.exe).

    Tablas (con timestamps locales):
      - sesiones(id, ts, departamento, municipio, sexo, edad, peso_kg, estatura_m, imc, glucosa, hba1c)
      - predicciones(id, sesion_id, riesgo_diabetes, clase_diabetes, riesgo_obesidad, clase_obesidad,
                     prev_soob, tasa_diabetes, pob_total, modelo_usado, explicacion,
                     created_at, created_at_local)
      - feature_vectors(id, sesion_id, payload_json, created_at, created_at_local)
      - event_logs(id, ts, ts_local, nivel, mensaje, meta_json)
      - outbox(id, sesion_id, payload_json, status, sig_prefix, created_at, created_at_local)
      - policy_thresholds(id INTEGER PRIMARY KEY CHECK (id=1), payload_json)

      NUEVO (chat):
      - chat_messages(id, sesion_id, ts, role, message, meta_json)
      - chat_state(id, sesion_id UNIQUE, ts_last, state_json)
    """
    def __init__(self):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        OUTBOX_DIR.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(DB_PATH))
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._ensure_schema()

    # ---------- Infra ----------
    def _table_has_column(self, table: str, column: str) -> bool:
        cur = self._conn.execute(f"PRAGMA table_info({table})")
        cols = [r[1] for r in cur.fetchall()]
        return column in cols

    def _ensure_index(self, name: str, ddl: str) -> None:
        try:
            self._conn.execute(ddl)
        except Exception:
            pass

    def _ensure_schema(self) -> None:
        c = self._conn.cursor()

        # sesiones
        c.execute("""
        CREATE TABLE IF NOT EXISTS sesiones (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            departamento TEXT,
            municipio TEXT,
            sexo TEXT,
            edad INTEGER,
            peso_kg REAL,
            estatura_m REAL,
            imc REAL,
            glucosa REAL,
            hba1c REAL
        )""")

        # predicciones (defaults en hora local)
        c.execute("""
        CREATE TABLE IF NOT EXISTS predicciones (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sesion_id INTEGER NOT NULL,
            riesgo_diabetes REAL,
            clase_diabetes TEXT,
            riesgo_obesidad REAL,
            clase_obesidad TEXT,
            prev_soob REAL,
            tasa_diabetes REAL,
            pob_total INTEGER,
            modelo_usado TEXT,
            explicacion TEXT,
            created_at TEXT NOT NULL DEFAULT (datetime('now','localtime')),
            FOREIGN KEY (sesion_id) REFERENCES sesiones(id) ON DELETE CASCADE
        )""")
        # migración: created_at_local
        if not self._table_has_column("predicciones", "created_at_local"):
            c.execute("ALTER TABLE predicciones ADD COLUMN created_at_local TEXT")
            c.execute("UPDATE predicciones SET created_at_local = created_at WHERE created_at_local IS NULL")

        # feature_vectors
        c.execute("""
        CREATE TABLE IF NOT EXISTS feature_vectors (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sesion_id INTEGER NOT NULL,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now','localtime')),
            FOREIGN KEY (sesion_id) REFERENCES sesiones(id) ON DELETE CASCADE
        )""")
        if not self._table_has_column("feature_vectors", "created_at_local"):
            c.execute("ALTER TABLE feature_vectors ADD COLUMN created_at_local TEXT")
            c.execute("UPDATE feature_vectors SET created_at_local = created_at WHERE created_at_local IS NULL")

        # event_logs 
        c.execute("""
        CREATE TABLE IF NOT EXISTS event_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,          -- UTC
            nivel TEXT NOT NULL,
            mensaje TEXT NOT NULL,
            meta_json TEXT
        )""")
        if not self._table_has_column("event_logs", "ts_local"):
            c.execute("ALTER TABLE event_logs ADD COLUMN ts_local TEXT")
            c.execute("UPDATE event_logs SET ts_local = COALESCE(ts_local, ts)")

        # outbox
        c.execute("""
        CREATE TABLE IF NOT EXISTS outbox (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sesion_id INTEGER NOT NULL,
            payload_json TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'NEW',
            sig_prefix TEXT,
            created_at TEXT NOT NULL DEFAULT (datetime('now','localtime')),
            FOREIGN KEY (sesion_id) REFERENCES sesiones(id) ON DELETE CASCADE
        )""")
        if not self._table_has_column("outbox", "created_at_local"):
            c.execute("ALTER TABLE outbox ADD COLUMN created_at_local TEXT")
            c.execute("UPDATE outbox SET created_at_local = created_at WHERE created_at_local IS NULL")

        # policy_thresholds
        c.execute("""
        CREATE TABLE IF NOT EXISTS policy_thresholds (
            id INTEGER PRIMARY KEY CHECK (id=1),
            payload_json TEXT
        )""")

        # ---------- Tablas de Chat ----------
        c.execute("""
        CREATE TABLE IF NOT EXISTS chat_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sesion_id INTEGER NOT NULL,
            ts TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('user','assistant')),
            message TEXT NOT NULL,
            meta_json TEXT,
            FOREIGN KEY (sesion_id) REFERENCES sesiones(id) ON DELETE CASCADE
        )""")

        c.execute("""
        CREATE TABLE IF NOT EXISTS chat_state (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sesion_id INTEGER UNIQUE NOT NULL,
            ts_last TEXT NOT NULL,
            state_json TEXT NOT NULL,
            FOREIGN KEY (sesion_id) REFERENCES sesiones(id) ON DELETE CASCADE
        )""")

        # Índices útiles
        self._ensure_index("idx_logs_ts_local",
            "CREATE INDEX IF NOT EXISTS idx_logs_ts_local ON event_logs(ts_local)")
        self._ensure_index("idx_pred_sesion",
            "CREATE INDEX IF NOT EXISTS idx_pred_sesion ON predicciones(sesion_id)")
        self._ensure_index("idx_feat_sesion",
            "CREATE INDEX IF NOT EXISTS idx_feat_sesion ON feature_vectors(sesion_id)")
        self._ensure_index("idx_outbox_created_local",
            "CREATE INDEX IF NOT EXISTS idx_outbox_created_local ON outbox(created_at_local)")
        self._ensure_index("idx_chat_msg_sesion_ts",
            "CREATE INDEX IF NOT EXISTS idx_chat_msg_sesion_ts ON chat_messages(sesion_id, ts)")
        self._ensure_index("idx_chat_state_sesion",
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_chat_state_sesion ON chat_state(sesion_id)")

        self._conn.commit()

    def ping(self) -> bool:
        try:
            cur = self._conn.execute("SELECT 1")
            cur.fetchone()
            return True
        except Exception:
            return False

    # ---------- Logging ----------
    def log_event(self, level: str, message: str, meta: Dict[str, Any] | None = None) -> None:
        """
        Guarda UTC (ts) y LOCAL (ts_local). No falla si hay error.
        """
        try:
            ts_utc = _now_utc_iso()
            ts_loc = _now_local_iso()
            if self._table_has_column("event_logs", "ts_local"):
                self._conn.execute(
                    "INSERT INTO event_logs(ts, ts_local, nivel, mensaje, meta_json) VALUES(?,?,?,?,?)",
                    (ts_utc, ts_loc, str(level or "INFO").upper(), str(message or ""), json.dumps(meta or {}, ensure_ascii=False)),
                )
            else:
                self._conn.execute(
                    "INSERT INTO event_logs(ts, nivel, mensaje, meta_json) VALUES(?,?,?,?)",
                    (ts_utc, str(level or "INFO").upper(), str(message or ""), json.dumps(meta or {}, ensure_ascii=False)),
                )
            self._conn.commit()
        except Exception:
            pass

    # ---------- Sesiones / Predicciones / Features ----------
    def create_session(self, payload: Dict[str, Any]) -> int:
        fields = ["ts","departamento","municipio","sexo","edad","peso_kg","estatura_m","imc","glucosa","hba1c"]
        vals = [payload.get(k) for k in fields]
        cur = self._conn.cursor()
        cur.execute(f"""
            INSERT INTO sesiones({",".join(fields)}) VALUES ({",".join(["?"]*len(fields))})
        """, vals)
        self._conn.commit()
        return int(cur.lastrowid)

    def append_prediction(self, sesion_id: int, pred: Dict[str, Any]) -> int:
        fields = [
            "sesion_id","riesgo_diabetes","clase_diabetes","riesgo_obesidad","clase_obesidad",
            "prev_soob","tasa_diabetes","pob_total","modelo_usado","explicacion"
        ]
        vals = [
            sesion_id,
            pred.get("riesgo_diabetes"), pred.get("clase_diabetes"),
            pred.get("riesgo_obesidad"), pred.get("clase_obesidad"),
            pred.get("prev_soob"), pred.get("tasa_diabetes"),
            pred.get("pob_total"), pred.get("modelo_usado"), pred.get("explicacion"),
        ]
        cur = self._conn.cursor()
        cur.execute(f"""
            INSERT INTO predicciones({",".join(fields)}) VALUES ({",".join(["?"]*len(fields))})
        """, vals)
        # set created_at_local explícito por si se insertó sin default (versiones antiguas)
        if self._table_has_column("predicciones", "created_at_local"):
            self._conn.execute(
                "UPDATE predicciones SET created_at_local=? WHERE rowid=last_insert_rowid()",
                (_now_local_iso(),)
            )
        self._conn.commit()
        return int(cur.lastrowid)

    def append_feature_vector(self, sesion_id: int, fv: Dict[str, Any]) -> int:
        cur = self._conn.cursor()
        cur.execute("""
            INSERT INTO feature_vectors(sesion_id, payload_json) VALUES (?,?)
        """, (sesion_id, json.dumps(fv, ensure_ascii=False)))
        if self._table_has_column("feature_vectors", "created_at_local"):
            self._conn.execute(
                "UPDATE feature_vectors SET created_at_local=? WHERE rowid=last_insert_rowid()",
                (_now_local_iso(),)
            )
        self._conn.commit()
        return int(cur.lastrowid)

    # ---------- Outbox ----------
    def export_session_to_outbox(self, sesion_id: int, actor: str = "ui") -> Dict[str, Any]:
        cur = self._conn.cursor()
        # sesión
        cur.execute("SELECT * FROM sesiones WHERE id=?", (sesion_id,))
        row_s = cur.fetchone()
        if not row_s:
            raise ValueError(f"Sesión {sesion_id} no existe.")

        cols_s = [d[0] for d in cur.description]
        session = dict(zip(cols_s, row_s))

        # última predicción de la sesión
        cur.execute("""
            SELECT * FROM predicciones WHERE sesion_id=? ORDER BY id DESC LIMIT 1
        """, (sesion_id,))
        row_p = cur.fetchone()
        prediction = None
        if row_p:
            cols_p = [d[0] for d in cur.description]
            prediction = dict(zip(cols_p, row_p))

        # último feature vector
        cur.execute("""
            SELECT payload_json FROM feature_vectors WHERE sesion_id=?
            ORDER BY id DESC LIMIT 1
        """, (sesion_id,))
        fv_row = cur.fetchone()
        fv_payload = json.loads(fv_row[0]) if fv_row and fv_row[0] else None

        payload = {
            "schema": "v1",
            "exported_at_utc": _now_utc_iso(),
            "exported_at_local": _now_local_iso(),
            "actor": actor,
            "session": session,
            "prediction": prediction,
            "feature_vector": fv_payload,
        }

        # Persistir en outbox (archivo + tabla)
        sig_prefix = f"S{sesion_id}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        outfile = OUTBOX_DIR / f"{sig_prefix}.json"
        outfile.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        cur.execute("""
            INSERT INTO outbox(sesion_id, payload_json, status, sig_prefix)
            VALUES (?,?,?,?)
        """, (sesion_id, json.dumps(payload, ensure_ascii=False), "NEW", sig_prefix))

        # marcar created_at_local explícito
        if self._table_has_column("outbox", "created_at_local"):
            self._conn.execute(
                "UPDATE outbox SET created_at_local=? WHERE rowid=last_insert_rowid()",
                (_now_local_iso(),)
            )

        self._conn.commit()
        return {"id": int(cur.lastrowid), "status": "NEW", "sig_prefix": sig_prefix, "path": str(outfile)}

    # ---------- Policy ----------
    def get_policy_thresholds(self) -> Optional[Dict[str, Any]]:
        try:
            cur = self._conn.execute("SELECT payload_json FROM policy_thresholds WHERE id=1")
            row = cur.fetchone()
            if row and row[0]:
                return json.loads(row[0])
        except Exception:
            pass
        return None

    def set_policy_thresholds(self, payload: Dict[str, Any]) -> None:
        pj = json.dumps(payload, ensure_ascii=False)
        self._conn.execute("""
            INSERT INTO policy_thresholds(id, payload_json)
            VALUES (1, ?)
            ON CONFLICT(id) DO UPDATE SET payload_json=excluded.payload_json
        """, (pj,))
        self._conn.commit()

    # ---------- Chat ----------
    def append_chat_message(self, sesion_id: int, role: str, message: str, meta: Dict[str, Any] | None = None) -> int:
        ts = _now_local_iso()
        meta_s = json.dumps(meta or {}, ensure_ascii=False)
        cur = self._conn.cursor()
        cur.execute("""
            INSERT INTO chat_messages(sesion_id, ts, role, message, meta_json)
            VALUES (?,?,?,?,?)
        """, (sesion_id, ts, role, message, meta_s))
        self._conn.commit()
        return int(cur.lastrowid)

    def save_chat_state(self, sesion_id: int, state: Dict[str, Any]) -> None:
        ts = _now_local_iso()
        payload = json.dumps(state or {}, ensure_ascii=False)
        self._conn.execute("""
            INSERT INTO chat_state(sesion_id, ts_last, state_json)
            VALUES (?,?,?)
            ON CONFLICT(sesion_id) DO UPDATE SET ts_last=excluded.ts_last, state_json=excluded.state_json
        """, (sesion_id, ts, payload))
        self._conn.commit()

    def load_chat_state(self, sesion_id: int) -> Dict[str, Any]:
        row = self._conn.execute("SELECT state_json FROM chat_state WHERE sesion_id=?", (sesion_id,)).fetchone()
        if not row:
            return {}
        try:
            return json.loads(row[0])
        except Exception:
            return {}
