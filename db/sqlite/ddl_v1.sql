-- db/sqlite/ddl_v1.sql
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
);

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
  ts TEXT DEFAULT (datetime('now')),
  FOREIGN KEY (sesion_id) REFERENCES sesiones(id)
);

CREATE TABLE IF NOT EXISTS feature_vectors (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  sesion_id INTEGER NOT NULL,
  payload_json TEXT,
  FOREIGN KEY (sesion_id) REFERENCES sesiones(id)
);

CREATE TABLE IF NOT EXISTS model_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT,
  algo TEXT,
  path TEXT,
  calibrated TEXT,
  created_at TEXT DEFAULT (datetime('now')),
  notes TEXT
);

CREATE TABLE IF NOT EXISTS policy_thresholds (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  target TEXT NOT NULL,
  p33 REAL,
  p66 REAL,
  floors_json TEXT
);

CREATE TABLE IF NOT EXISTS chat_turns (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  sesion_id INTEGER NOT NULL,
  ts TEXT NOT NULL,
  role TEXT,
  content TEXT,
  meta_json TEXT,
  FOREIGN KEY (sesion_id) REFERENCES sesiones(id)
);

CREATE TABLE IF NOT EXISTS event_logs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT NOT NULL,
  nivel TEXT,
  mensaje TEXT,
  meta_json TEXT
);
