# src/entrenamiento_modelo.py

from __future__ import annotations
import argparse, re, unicodedata, json, datetime
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score, f1_score,
    roc_curve
)
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
import joblib

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

# -------------------- Paths --------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_PROCESADO = ROOT / "data" / "procesado" / "base_municipal.parquet"
DATA_TRAIN = ROOT / "data" / "fuente" / "clinico_entrenamiento.csv"
MODELS_DIR = ROOT / "modelos" 
DOCS_DIR = ROOT / "docs"
MODELS_DIR.mkdir(exist_ok=True, parents=True)
DOCS_DIR.mkdir(exist_ok=True, parents=True)

# Semilla única para reproducibilidad en todo el módulo
GLOBAL_SEED = 42
np.random.seed(GLOBAL_SEED)

# -------------------- Utils de texto  --------------------
def strip_accents_upper(s: str) -> str:
    if s is None or (isinstance(s,float) and np.isnan(s)): return ""
    s = str(s)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.replace("ñ","n").replace("Ñ","N")
    s = re.sub(r"[^\w\s-]", " ", s).upper()
    s = re.sub(r"\s+", " ", s).strip()
    return s

def make_key(dep: str, mun: str) -> str:
    depk = strip_accents_upper(dep).replace("DEPTO","DEPARTAMENTO")
    munk = strip_accents_upper(mun).replace("MUNIC.","MUNICIPIO").replace("MUN","MUNICIPIO")
    return f"{depk}|{munk}"

# -------------------- Carga de priors (último año por municipio) --------------------
def load_priors() -> pd.DataFrame:
    if not DATA_PROCESADO.exists():
        raise FileNotFoundError(f"No existe {DATA_PROCESADO}. Ejecuta primero src.data_pipeline")
    pri = pd.read_parquet(DATA_PROCESADO)
    pri_recent = (pri.sort_values("anio")
                    .groupby(["dep_key","mun_key","key"], as_index=False)
                    .agg({"prev_soob":"last","tasa_diabetes":"last",
                          "pob_total":"last","pob_h":"last","pob_m":"last"}))
    counts = pri_recent.groupby("mun_key")["key"].nunique().reset_index(name="keys_n")
    pri_recent = pri_recent.merge(counts, on="mun_key", how="left")
    return pri_recent

# -------------------- Carga de dataset clínico --------------------
def load_training_dataset() -> Optional[pd.DataFrame]:
    if not DATA_TRAIN.exists(): return None
    df = pd.read_csv(DATA_TRAIN, encoding="utf-8-sig")
    required = ["departamento","municipio","sexo","edad","imc","glucosa","ayunas"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"Falta columna requerida '{c}' en {DATA_TRAIN.name}")
    if ("y_diabetes" not in df.columns) and ("y_obesidad" not in df.columns):
        raise ValueError("Se requiere al menos y_diabetes o y_obesidad (0/1).")

    # normaliza claves geo y sexo
    df["dep_key"] = df["departamento"].map(strip_accents_upper)
    df["mun_key"] = df["municipio"].map(strip_accents_upper)
    df["key"] = df.apply(lambda r: make_key(r["departamento"], r["municipio"]), axis=1)
    df["sexo"] = df["sexo"].astype(str).str.upper().str.strip().map({"H":"H","M":"M","F":"M"}).fillna("H")

    # casteos numéricos
    for c in ["edad","imc","glucosa","hba1c","ayunas","act_fisica","frutas_diario","medic_hta","glucosa_alta_previa"]:
        if c in df.columns: df[c] = pd.to_numeric(df[c], errors="coerce")

    # familia DM categórica
    if "fam_diabetes" in df.columns:
        df["fam_diabetes"] = df["fam_diabetes"].fillna("ninguno").astype(str)
    else:
        df["fam_diabetes"] = "ninguno"

    return df

# -------------------- Union features: clínico + priors municipales --------------------
def assemble_features(df_clin: pd.DataFrame, priors: pd.DataFrame) -> pd.DataFrame:
    pri_num = priors[["dep_key","mun_key","key","prev_soob","tasa_diabetes","pob_total","pob_h","pob_m","keys_n"]].copy()
    df = df_clin.merge(pri_num.drop(columns=["keys_n"]), on=["dep_key","mun_key","key"], how="left", validate="m:1")

    missing_all = df[["prev_soob","tasa_diabetes","pob_total"]].isna().all(axis=1)
    if missing_all.any():
        pri_uni = pri_num[pri_num["keys_n"] == 1].drop(columns=["key","keys_n"]).drop_duplicates(subset=["mun_key"])
        df = df.merge(pri_uni, on=["mun_key"], how="left", suffixes=("","_mun"))
        for c in ["prev_soob","tasa_diabetes","pob_total","pob_h","pob_m"]:
            fill = df[c].isna() & df[f"{c}_mun"].notna()
            df.loc[fill, c] = df.loc[fill, f"{c}_mun"]
            df = df.drop(columns=[f"{c}_mun"])

    for c in ["prev_soob","tasa_diabetes","pob_total","pob_h","pob_m"]:
        if c in df.columns: df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

# -------------------- Partición X/y --------------------
def get_xy(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    num_candidates = [
        "edad","imc","glucosa","hba1c","prev_soob","tasa_diabetes","pob_total","pob_h","pob_m",
        
        "ayunas","act_fisica","frutas_diario","medic_hta","glucosa_alta_previa"
    ]
    num_cols = [c for c in num_candidates if (c in df.columns and (~df[c].isna()).any())]

    cat_candidates = ["sexo","fam_diabetes"]
    cat_cols = [c for c in cat_candidates if (c in df.columns and (~df[c].isna()).any())]

    y_col = "y_diabetes" if target=="diabetes" else "y_obesidad"
    if y_col not in df.columns:
        raise ValueError(f"No existe columna objetivo {y_col} en el dataset clínico.")
    X = df[num_cols + cat_cols].copy()
    y = df[y_col].astype(int)
    return X, y, num_cols, cat_cols

# -------------------- Pipeline --------------------
def build_pipeline(num_cols: List[str], cat_cols: List[str], algo: str):
    """
    Devuelve un Pipeline sklearn listo para .fit/.predict_proba.
    - Imputer (median / most_frequent)
    - StandardScaler para numéricas
    - OneHotEncoder(handle_unknown='ignore') para categóricas
    - Clasificador: LogReg (balanced) o XGBClassifier
    """
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    pre = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])
    if algo == "logreg":
        clf = LogisticRegression(
            max_iter=600,
            class_weight="balanced",
            solver="lbfgs",
            random_state=GLOBAL_SEED
        )
    elif algo == "xgb":
        clf = XGBClassifier(
            n_estimators=350, learning_rate=0.05, max_depth=4,
            subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
            eval_metric="logloss", tree_method="hist",
            random_state=GLOBAL_SEED
        )
    else:
        raise ValueError(algo)
    return Pipeline([("pre", pre), ("clf", clf)])

# -------------------- OOF y métricas --------------------
def oof_predict_proba(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, kfold: int):
    skf = StratifiedKFold(n_splits=kfold, shuffle=True, random_state=GLOBAL_SEED)
    y_true_all, y_prob_all, estimators = [], [], []
    for tr, te in skf.split(X, y):
        est = clone(pipe)
        est.fit(X.iloc[tr], y.iloc[tr])
        estimators.append(est)
        try:
            prob = est.predict_proba(X.iloc[te])[:,1]
        except Exception:
            prob = est.predict(X.iloc[te]).astype(float)
        y_true_all.append(y.iloc[te].values)
        y_prob_all.append(prob)
    return np.concatenate(y_true_all), np.concatenate(y_prob_all), estimators

def optimal_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    j = tpr - fpr
    t_youden = float(thr[int(np.argmax(j))])
    # F1 greedy
    uniq = np.unique(np.round(y_prob, 4))
    grid = np.unique(np.concatenate([uniq, np.linspace(0,1,501)]))
    best, best_t = -1.0, 0.5
    for t in grid:
        y_hat = (y_prob >= t).astype(int)
        f1 = f1_score(y_true, y_hat, zero_division=0)
        if f1 > best: best, best_t = f1, float(t)
    return {"youden": t_youden, "f1": best_t}

def band_thresholds(y_prob: np.ndarray) -> Dict[str, float]:
    p33, p66 = float(np.percentile(y_prob,33)), float(np.percentile(y_prob,66))
    if p66 <= p33: p66 = min(0.99, p33+1e-3)
    return {"p33": p33, "p66": p66}

def permutation_importances_over_pipeline(estimator: Pipeline, X: pd.DataFrame, y: pd.Series,
                                          feature_names=None, n_repeats=5) -> pd.DataFrame:
    """
    Importancias por permutación sin abrir consolas en Windows.
    - En Windows: n_jobs=1 (sin procesos hijos -> sin ventanas).
    - En otros SO: n_jobs=-1 (paralelo).
    Puedes forzar desactivar paralelo con VITALIA_NO_PARALLEL=1.
    """
    try:
        no_parallel = os.getenv("VITALIA_NO_PARALLEL", "0") == "1"
        use_n_jobs = 1 if (os.name == "nt" or no_parallel) else -1

        res = permutation_importance(
            estimator, X, y,
            n_repeats=n_repeats,
            random_state=GLOBAL_SEED,
            n_jobs=use_n_jobs,
        )
        feats = list(feature_names) if feature_names is not None else list(X.columns)
        return (pd.DataFrame({
                    "feature": feats,
                    "importance_mean": res.importances_mean,
                    "importance_std": res.importances_std
                })
                .sort_values("importance_mean", ascending=False))
    except Exception:
        return pd.DataFrame(columns=["feature","importance_mean","importance_std"])

# -------------------- Helpers de persistencia --------------------
def _save_thresholds(target: str, algo_suffix: str, thresholds: Dict[str, Dict[str,float]]):
    thr_path = DOCS_DIR / f"thresholds_{target}_{algo_suffix}.json"
    payload = {
        "target": target,
        "algo": algo_suffix,
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "decision_thresholds": {"binary_optimal": thresholds["binary_optimal"], "bands": thresholds["bands"]},
        "notes": "Umbrales; 'bands' definen BAJO/MEDIO/ALTO."
    }
    with open(thr_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f">> Thresholds: {thr_path.name}")

def _save_importances(path_stub: str, importances: pd.DataFrame):
    imp_path = DOCS_DIR / f"feature_importance_{path_stub}.csv"
    importances.to_csv(imp_path, index=False, encoding="utf-8-sig")
    print(f">> Importancias: {imp_path.name}")

def _save_metrics(path_stub: str, metrics_dict: Dict[str,float]):
    met_path = DOCS_DIR / f"metrics_{path_stub}.csv"
    pd.DataFrame([metrics_dict]).to_csv(met_path, index=False, encoding="utf-8-sig")
    print(f">> Métricas: {met_path.name}")

def _save_schema(target: str, algo: str, features_schema: Dict[str, list]):
    sch_path = DOCS_DIR / f"features_schema_{target}_{algo}.json"
    payload = {
        "target": target, "algo": algo, "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "num_cols": features_schema["numeric"], "cat_cols": features_schema["categorical"]
    }
    with open(sch_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f">> Features schema: {sch_path.name}")

def _save_model(path_stub: str, model: Pipeline):
    mdl_path = MODELS_DIR / f"model_{path_stub}.joblib"
    joblib.dump(model, mdl_path)
    print(f">> Guardado modelo: {mdl_path.name}")

def _save_calibration_curve(target: str, algo: str, method: str, y_true: np.ndarray, y_prob: np.ndarray):
    path = DOCS_DIR / f"calibration_{target}_{algo}_{method}.csv"
    pd.DataFrame({"y_true": y_true, "y_prob": y_prob}).to_csv(path, index=False, encoding="utf-8-sig")
    print(f">> Calibración: {path.name}")

# -------------------- Calibración con split de validación --------------------
def make_calibrated_pipelines(base_estimator: Pipeline,
                              X: pd.DataFrame, y: pd.Series,
                              algo: str,
                              valid_size: float = 0.2) -> dict:
    """
    Split estratificado: train/valid. Se ajusta el pipeline base en train,
    y se calibra el clasificador en valid (sigmoid e isotonic).
    Devuelve:
      {
        "sigmoid": {"model": Pipeline, "metrics": {...}, "thr": {...}, "y_true": np.ndarray, "y_prob": np.ndarray},
        "isotonic": {...}
      }
    """
    X_tr, X_va, y_tr, y_va = train_test_split(
        X, y, test_size=valid_size, stratify=y, random_state=GLOBAL_SEED
    )

    est = clone(base_estimator)
    est.fit(X_tr, y_tr)

    pre = est.named_steps["pre"]
    clf = est.named_steps["clf"]
    X_va_t = pre.transform(X_va)

    out = {}
    for method in ("sigmoid", "isotonic"):
        try:
            cal = CalibratedClassifierCV(base_estimator=clf, method=method, cv="prefit")
            cal.fit(X_va_t, y_va)
            # Nuevo pipeline: pre (fitted) + clf calibrado (fitted)
            cal_pipe = Pipeline([("pre", pre), ("clf", cal)])

            # Probs en valid
            try:
                y_prob = cal_pipe.predict_proba(X_va)[:,1]
            except Exception:
                y_prob = cal_pipe.predict(X_va).astype(float)

            # Métricas en valid y thresholds
            th_bin = optimal_thresholds(y_va.values, y_prob)
            thr = {"binary_optimal": th_bin, "bands": band_thresholds(y_prob)}
            metrics = {
                "roc_auc": float(roc_auc_score(y_va, y_prob)),
                "accuracy": float(accuracy_score(y_va, (y_prob>=th_bin["f1"]).astype(int))),
                "precision": float(precision_score(y_va, (y_prob>=th_bin["f1"]).astype(int), zero_division=0)),
                "recall": float(recall_score(y_va, (y_prob>=th_bin["f1"]).astype(int), zero_division=0)),
                "f1": float(f1_score(y_va, (y_prob>=th_bin["f1"]).astype(int), zero_division=0)),
            }

            out[method] = {"model": cal_pipe, "metrics": metrics, "thr": thr, "y_true": y_va.values, "y_prob": y_prob}
        except Exception:
            pass

    return out

# -------------------- CLI principal --------------------
def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--target", choices=["diabetes","obesidad"], required=True)
    pa.add_argument("--kfold", type=int, default=5)
    pa.add_argument("--algo", choices=["logreg","xgb"], default="logreg")
    pa.add_argument("--no-cal", action="store_true", help="Desactiva generación de variantes calibradas")
    args = pa.parse_args()

    if args.algo == "xgb" and not HAS_XGB:
        print("!! xgboost no está instalado. Continuaré con LogisticRegression.")
        args.algo = "logreg"

    pri = load_priors()
    df_train = load_training_dataset()
    if df_train is None:
        print("!! No se encontró data/fuente/clinico_entrenamiento.csv")
        return

    df_feat = assemble_features(df_train, pri)
    X, y, num_cols, cat_cols = get_xy(df_feat, args.target)
    pipe = build_pipeline(num_cols, cat_cols, args.algo)

    print(f">> Entrenando (OOF) {args.algo.upper()} con KFold={args.kfold} (seed={GLOBAL_SEED}) ...")
    y_true, y_prob, estimators = oof_predict_proba(pipe, X, y, kfold=args.kfold)

    bin_thrs = optimal_thresholds(y_true, y_prob)
    thr_report = bin_thrs["f1"]
    metrics_oof_at_opt = {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, (y_prob>=thr_report).astype(int))),
        "precision": float(precision_score(y_true, (y_prob>=thr_report).astype(int), zero_division=0)),
        "recall": float(recall_score(y_true, (y_prob>=thr_report).astype(int), zero_division=0)),
        "f1": float(f1_score(y_true, (y_prob>=thr_report).astype(int), zero_division=0)),
    }
    bands = band_thresholds(y_prob)
    thresholds_base = {"binary_optimal": bin_thrs, "bands": bands}

    final_est = estimators[-1]
    imp_df_base = permutation_importances_over_pipeline(final_est, X, y, feature_names=X.columns)

    # Guardar artefactos BASE
    features_schema = {"numeric": num_cols, "categorical": cat_cols}
    base_stub = f"{args.target}_{args.algo}"
    _save_model(base_stub, final_est)
    _save_metrics(base_stub, metrics_oof_at_opt)
    _save_importances(base_stub, imp_df_base)
    _save_thresholds(args.target, args.algo, thresholds_base)
    _save_schema(args.target, args.algo, features_schema)

    # ---- Calibración  ----
    if not args.no_cal:
        print(">> Calibrando con validación estratificada (sigmoid + isotonic)...")
        cal = make_calibrated_pipelines(pipe, X, y, algo=args.algo, valid_size=0.2)

        # SIGMOID
        if "sigmoid" in cal:
            sig = cal["sigmoid"]
            stub = f"{args.target}_{args.algo}_cal_sigmoid"
            _save_model(stub, sig["model"])
            _save_metrics(stub, sig["metrics"])
            _save_thresholds(args.target, f"{args.algo}_cal_sigmoid", sig["thr"])
            _save_calibration_curve(args.target, args.algo, "sigmoid", sig["y_true"], sig["y_prob"])
            try:
                imp_sig = permutation_importances_over_pipeline(sig["model"], X, y, feature_names=X.columns)
            except Exception:
                imp_sig = imp_df_base.copy()
            _save_importances(stub, imp_sig)

        # ISOTONIC
        if "isotonic" in cal:
            iso = cal["isotonic"]
            stub = f"{args.target}_{args.algo}_cal_isotonic"
            _save_model(stub, iso["model"])
            _save_metrics(stub, iso["metrics"])
            _save_thresholds(args.target, f"{args.algo}_cal_isotonic", iso["thr"])
            _save_calibration_curve(args.target, args.algo, "isotonic", iso["y_true"], iso["y_prob"])
            try:
                imp_iso = permutation_importances_over_pipeline(iso["model"], X, y, feature_names=X.columns)
            except Exception:
                imp_iso = imp_df_base.copy()
            _save_importances(stub, imp_iso)

    print(">> Entrenamiento completado.")

if __name__ == "__main__":
    main()
