# src/calibracion.py
from __future__ import annotations
import argparse, json, datetime
from pathlib import Path
from typing import Tuple, Dict, Optional, List

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    brier_score_loss, roc_auc_score, precision_recall_fscore_support,
    accuracy_score, f1_score, roc_curve
)
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone
import joblib

# ---------- Imports  ----------
try:
    from VitalIA.src.entrenamiento_modelo import (
        load_priors, load_training_dataset, assemble_features, get_xy, build_pipeline,
        permutation_importances_over_pipeline
    )
except Exception:
    from src.entrenamiento_modelo import (
        load_priors, load_training_dataset, assemble_features, get_xy, build_pipeline,
        permutation_importances_over_pipeline
    )

# -------------------- Paths y constantes --------------------
ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "modelos"  
DOCS_DIR = ROOT / "docs"
POLICY_PATH = DOCS_DIR / "policy_thresholds.json"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)

GLOBAL_SEED = 42

# ---------- helpers schema/columnas ----------
EXCLUDE_COLS = {
    "y_diabetes", "y_obesidad", "es_prediabetes",
    "departamento", "municipio", "dep_key", "mun_key", "key", "anio"
}

def pick_algo(target: str, algo_arg: str) -> Tuple[str, Optional[Path]]:
    """
    Decide qué algoritmo usar (xgb/logreg). Si algo=auto -> prioriza XGB si existe schema.
    Retorna (algo, path_schema_o_None).
    """
    if algo_arg not in {"auto", "xgb", "logreg"}:
        raise ValueError("--algo debe ser auto|xgb|logreg")

    def schema_path_for(a: str) -> Path:
        return DOCS_DIR / f"features_schema_{target}_{a}.json"

    if algo_arg == "auto":
        if schema_path_for("xgb").exists():
            algo = "xgb"; schema_path = schema_path_for("xgb")
        elif schema_path_for("logreg").exists():
            algo = "logreg"; schema_path = schema_path_for("logreg")
        else:
            algo = "logreg"; schema_path = None
    else:
        algo = algo_arg
        p = schema_path_for(algo)
        schema_path = p if p.exists() else None

    return algo, schema_path

def load_schema(schema_path: Optional[Path]) -> Dict:
    if schema_path is None:
        return {}
    try:
        with open(schema_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

def deduce_cols_from_df(df_feat: pd.DataFrame, candidate_cols: Optional[List[str]] = None) -> Tuple[List[str], List[str]]:
    """
    Deduce numéricas y categóricas a partir de dtypes del dataframe preparado.
    - Si candidate_cols se pasa, restringe a esas columnas.
    - Excluye columnas objetivo/auxiliares (EXCLUDE_COLS).
    """
    cols = candidate_cols if candidate_cols is not None else list(df_feat.columns)
    cols = [c for c in cols if c not in EXCLUDE_COLS]
    num_cols, cat_cols = [], []
    for c in cols:
        if c not in df_feat.columns:
            continue
        if pd.api.types.is_numeric_dtype(df_feat[c]):
            num_cols.append(c)
        else:
            cat_cols.append(c)
    return num_cols, cat_cols

def extract_num_cat(schema: Dict, df_feat: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """
    Obtiene (num_cols, cat_cols) a partir del schema o deduce desde df_feat.
    Acepta:
      - {"num_cols":[...], "cat_cols":[...]}  -> directo
      - {"features":[...]} o {"columns":[...]} -> deduce por dtype
      - {} -> deduce desde todas las columnas del df_feat
    """
    if "num_cols" in schema and "cat_cols" in schema:
        num_cols = list(schema.get("num_cols", []))
        cat_cols = list(schema.get("cat_cols", []))
        return num_cols, cat_cols

    for k in ("features", "columns", "cols", "all_features"):
        if k in schema and isinstance(schema[k], list) and schema[k]:
            candidates = [str(x) for x in schema[k]]
            return deduce_cols_from_df(df_feat, candidates)

    return deduce_cols_from_df(df_feat)

# ---------- métricas y thresholds ----------
def metrics_table(y_true, y_prob, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    auc = roc_auc_score(y_true, y_prob)
    brier = brier_score_loss(y_true, y_prob)
    return {"roc_auc": float(auc), "accuracy": float(acc),
            "precision": float(prec), "recall": float(rec),
            "f1": float(f1), "brier": float(brier)}

def reliability_bins(y_true, y_prob, n_bins: int) -> pd.DataFrame:
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")
    return pd.DataFrame({"bin_true_rate": prob_true, "bin_mean_pred": prob_pred})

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
    p33, p66 = float(np.percentile(y_prob, 33)), float(np.percentile(y_prob, 66))
    if p66 <= p33: p66 = min(0.99, p33 + 1e-3)
    return {"p33": p33, "p66": p66}

# ---------- OOF calibrado y modelo final ----------
def fit_calibrated_oof_and_full(X: pd.DataFrame, y: pd.Series,
                                algo: str, num_cols: list, cat_cols: list,
                                method: str, kfold: int):
    """
    Calcula probabilidades OOF calibradas con KFold y ajusta un calibrador final sobre 100% de datos.
    Retorna (y_prob_oof, model_calibrated_full).
    """
    base = build_pipeline(num_cols, cat_cols, algo)
    skf = StratifiedKFold(n_splits=kfold, shuffle=True, random_state=GLOBAL_SEED)

    y_prob_oof = np.zeros(len(y), dtype=float)

    # OOF calibrado
    for tr_idx, va_idx in skf.split(X, y):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr = y.iloc[tr_idx]

        cal_fold = CalibratedClassifierCV(
            estimator=clone(base), method=method, cv=5
        )
        cal_fold.fit(X_tr, y_tr)
        y_prob_oof[va_idx] = cal_fold.predict_proba(X_va)[:, 1]

    # Modelo calibrado final (entrenado en 100% de datos)
    model_cal_full = CalibratedClassifierCV(
        estimator=clone(base), method=method, cv=5
    )
    model_cal_full.fit(X, y)

    return y_prob_oof, model_cal_full

def update_policy(policy_path: Path, target: str, y_prob: np.ndarray,
                  p33: Optional[float] = None, p66: Optional[float] = None):
    if p33 is None or p66 is None:
        p33 = float(np.percentile(y_prob, 33))
        p66 = float(np.percentile(y_prob, 66))

    if policy_path.exists():
        try:
            with open(policy_path, "r", encoding="utf-8") as f:
                pol = json.load(f)
        except Exception:
            pol = {}
    else:
        pol = {}

    # Defaults si faltan
    pol.setdefault("diabetes", {"p33": 0.10, "p66": 0.20})
    pol.setdefault("obesidad", {"p33": 0.10, "p66": 0.20})
    pol.setdefault("floors", {"prediabetes": 0.08, "diabetes": 0.25})

    tgt = pol.get(target, {})
    tgt.update({"p33": p33, "p66": p66})
    pol[target] = tgt

    with open(policy_path, "w", encoding="utf-8") as f:
        json.dump(pol, f, ensure_ascii=False, indent=2)

# ---------- persistencia específica para calibrados ----------
def save_thresholds_calibrated(target: str, algo: str, method: str,
                               y_true: np.ndarray, y_prob: np.ndarray):
    thr_bin = optimal_thresholds(y_true, y_prob)
    thr_bands = band_thresholds(y_prob)
    payload = {
        "target": target,
        "algo": f"{algo}_cal_{method}",
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "decision_thresholds": {"binary_optimal": thr_bin, "bands": thr_bands},
        "notes": "Umbrales en OOF calibrado; 'bands' definen BAJO/MEDIO/ALTO."
    }
    thr_path = DOCS_DIR / f"thresholds_{target}_{algo}_cal_{method}.json"
    with open(thr_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return thr_bin, thr_bands

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["diabetes","obesidad"], required=True)
    ap.add_argument("--algo", choices=["auto","xgb","logreg"], default="auto")
    ap.add_argument("--kfold", type=int, default=5)
    ap.add_argument("--bins", type=int, default=12)
    ap.add_argument("--update-policy", action="store_true")
    args = ap.parse_args()

    algo, schema_path = pick_algo(args.target, args.algo)
    schema = load_schema(schema_path)

    # 1) datos
    priors = load_priors()
    df_train = load_training_dataset()
    if df_train is None:
        raise FileNotFoundError("No existe data/fuente/clinico_entrenamiento.csv. Genera o carga datos primero.")
    df_feat = assemble_features(df_train, priors)

    # 2) columnas 
    num_cols, cat_cols = extract_num_cat(schema, df_feat)
    if not (num_cols or cat_cols):
        
        num_cols, cat_cols = deduce_cols_from_df(df_feat)

    # 3) matriz y vector objetivo (garantiza coherencia con etiquetas)
    X_all, y_all, _, _ = get_xy(df_feat, args.target)
    X_use = X_all[num_cols + cat_cols] if (num_cols or cat_cols) else X_all

    print(f">> Calibrando {args.target.upper()} con {algo.upper()} | KFold={args.kfold} | seed={GLOBAL_SEED}")
    print(f"   Numéricas: {len(num_cols)} | Categóricas: {len(cat_cols)}")

    results = []
    for method in ["sigmoid", "isotonic"]:
        # OOF calibrado + modelo calibrado final
        y_prob_oof, model_cal = fit_calibrated_oof_and_full(
            X_use, y_all, algo, num_cols, cat_cols, method=method, kfold=args.kfold
        )

        # Métricas OOF calibradas
        met = metrics_table(y_all.values, y_prob_oof, threshold=0.5)
        met["method"] = method
        results.append(met)

        # Curva de confiabilidad (bins uniformes)
        rel = reliability_bins(y_all.values, y_prob_oof, n_bins=args.bins)
        rel_path = DOCS_DIR / f"calibration_{args.target}_{algo}_{method}.csv"
        rel.to_csv(rel_path, index=False, encoding="utf-8-sig")

        # Guardar modelo calibrado final
        out_model = MODELS_DIR / f"model_{args.target}_{algo}_cal_{method}.joblib"
        joblib.dump(model_cal, out_model)

        # Thresholds para calibrados (OOF)
        thr_bin, thr_bands = save_thresholds_calibrated(args.target, algo, method, y_all.values, y_prob_oof)

        # Métricas por método (umbral F1 OOF)
        f1_t = thr_bin["f1"]
        acc_f1 = accuracy_score(y_all, (y_prob_oof >= f1_t).astype(int))
        prc, rcl, f1v, _ = precision_recall_fscore_support(
            y_all, (y_prob_oof >= f1_t).astype(int), average="binary", zero_division=0
        )
        met_report = {
            **met,
            "accuracy@f1": float(acc_f1),
            "precision@f1": float(prc),
            "recall@f1": float(rcl),
            "f1@f1": float(f1v),
        }
        met_path = DOCS_DIR / f"metrics_{args.target}_{algo}_cal_{method}.csv"
        pd.DataFrame([met_report]).to_csv(met_path, index=False, encoding="utf-8-sig")

        # Importancias por permutación sobre todo el dataset (robusto si falla)
        try:
            imp_df = permutation_importances_over_pipeline(model_cal, X_use, y_all, feature_names=X_use.columns)
        except Exception:
            imp_df = pd.DataFrame(columns=["feature","importance_mean","importance_std"])
        imp_path = DOCS_DIR / f"feature_importance_{args.target}_{algo}_cal_{method}.csv"
        imp_df.to_csv(imp_path, index=False, encoding="utf-8-sig")

        print(f"   [{method}] ROC-AUC={met['roc_auc']:.4f} | Brier={met['brier']:.4f}  -> "
              f"{rel_path.name}, {out_model.name}, {met_path.name}")

        # Política (percentiles)
        if args.update_policy:
            update_policy(POLICY_PATH, args.target, y_prob_oof)

    # Resumen comparativo de métodos
    df_res = pd.DataFrame(results).sort_values("brier")
    sum_path = DOCS_DIR / f"calibration_summary_{args.target}_{algo}.csv"
    df_res.to_csv(sum_path, index=False, encoding="utf-8-sig")
    print(f">> Resumen calibración -> {sum_path.name}")
    if args.update_policy:
        print(f">> policy_thresholds.json actualizado con percentiles de {args.target}.")

if __name__ == "__main__":
    main()
