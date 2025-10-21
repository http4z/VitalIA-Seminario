" src/validador_municipal.py"
# ------------------------------------------------------------

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "procesado" / "base_municipal.parquet"
DOCS = ROOT / "docs"
OUT_DIR = DOCS / "validation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def load_base(year: str | int = "latest") -> pd.DataFrame:
    if not DATA.exists():
        raise FileNotFoundError(f"No existe {DATA}")
    df = pd.read_parquet(DATA)
    for c in ("departamento","municipio","dep_key","mun_key","key"):
        if c in df.columns:
            df[c] = df[c].astype(str)
    if year == "latest":
        # último año por municipio
        df = (df.sort_values("anio")
                .groupby(["dep_key","mun_key","key","departamento","municipio"], as_index=False)
                .last())
    else:
        try:
            y = int(year)
            df = df[df["anio"] == y].copy()
        except Exception:
            raise ValueError("--year debe ser 'latest' o un entero (ej. 2024).")
    return df

def coverage_report(df: pd.DataFrame) -> dict:
    cov_prev = float((~df["prev_soob"].isna()).mean())
    cov_tasa = float((~df["tasa_diabetes"].isna()).mean())
    return {"rows": int(len(df)), "cov_prev_soob": cov_prev, "cov_tasa_diabetes": cov_tasa}

def range_checks(df: pd.DataFrame) -> pd.DataFrame:
    """
    Marca filas con prev_soob fuera de [0,1], tasa_diabetes <0 o >0.1 (extremo),
    y población total nula/negativa.
    """
    flags = pd.DataFrame(index=df.index)
    flags["prev_out_of_range"] = ~df["prev_soob"].between(0, 1, inclusive="both")
    flags["tasa_out_of_range"] = ~df["tasa_diabetes"].between(0, 0.1, inclusive="both")
    flags["pob_invalid"] = df["pob_total"].isna() | (df["pob_total"] <= 0)
    return flags

def outliers_department(df: pd.DataFrame, col: str, z_cut: float = 3.5) -> pd.DataFrame:
    """
    Z-score por departamento, marcando |z|>z_cut.
    """
    out = []
    for dep, g in df.groupby("dep_key"):
        mu = g[col].mean(skipna=True)
        sd = g[col].std(skipna=True)
        if sd <= 0 or np.isnan(sd):
            continue
        z = (g[col] - mu) / sd
        o = g[np.abs(z) > z_cut].copy()
        if len(o):
            o["zscore"] = z.loc[o.index]
            out.append(o)
    if out:
        return pd.concat(out, ignore_index=True)
    return pd.DataFrame(columns=df.columns.tolist() + ["zscore"])

def outliers_country_iqr(df: pd.DataFrame, col: str, k: float = 1.5) -> pd.DataFrame:
    """
    Outliers globales por IQR (boxplot rule).
    """
    s = df[col].dropna()
    if s.empty:
        return pd.DataFrame(columns=df.columns)
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - k * iqr, q3 + k * iqr
    return df[(df[col] < lo) | (df[col] > hi)].copy()

def save_csv(df: pd.DataFrame, name: str):
    if df is None or df.empty:
        return
    df.to_csv(OUT_DIR / name, index=False, encoding="utf-8-sig")

def write_summary(md: str):
    (OUT_DIR / "municipal_validation.md").write_text(md, encoding="utf-8")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", default="latest", help="'latest' (default) o año específico (ej. 2024)")
    args = ap.parse_args()

    df = load_base(args.year)
    cov = coverage_report(df)
    flags = range_checks(df)

    invalid_prev = df[flags["prev_out_of_range"]]
    invalid_tasa = df[flags["tasa_out_of_range"]]
    invalid_pob  = df[flags["pob_invalid"]]

    # Outliers (solo si la columna existe)
    out_z_tasa   = outliers_department(df.dropna(subset=["tasa_diabetes"]), "tasa_diabetes")
    out_iqr_tasa = outliers_country_iqr(df.dropna(subset=["tasa_diabetes"]), "tasa_diabetes")
    out_iqr_prev = outliers_country_iqr(df.dropna(subset=["prev_soob"]),     "prev_soob")

    # Guardar CSVs (nombres consistentes)
    save_csv(invalid_prev[["departamento","municipio","anio","prev_soob"]],              "invalid_prev_soob.csv")
    save_csv(invalid_tasa[["departamento","municipio","anio","tasa_diabetes"]],          "invalid_tasa_diabetes.csv")
    save_csv(invalid_pob[["departamento","municipio","anio","pob_total"]],               "invalid_poblacion.csv")
    save_csv(out_z_tasa[["departamento","municipio","anio","tasa_diabetes","zscore"]],   "outliers_tasa_dep_zscore.csv")
    save_csv(out_iqr_tasa[["departamento","municipio","anio","tasa_diabetes"]],          "outliers_tasa_country_iqr.csv")
    save_csv(out_iqr_prev[["departamento","municipio","anio","prev_soob"]],              "outliers_prev_country_iqr.csv")

    md = [
        "# Validación municipal (base_municipal)",
        "",
        f"- Filas: **{cov['rows']:,}**",
        f"- Cobertura prev_soob: **{cov['cov_prev_soob']*100:.1f}%**",
        f"- Cobertura tasa_diabetes: **{cov['cov_tasa_diabetes']*100:.1f}%**",
        "",
        "## Archivos generados",
        "- `invalid_prev_soob.csv`: prev_soob fuera de [0,1].",
        "- `invalid_tasa_diabetes.csv`: tasa_diabetes fuera de [0,0.1].",
        "- `invalid_poblacion.csv`: población nula/negativa.",
        "- `outliers_tasa_dep_zscore.csv`: outliers de tasa por departamento (|z|>3.5).",
        "- `outliers_tasa_country_iqr.csv`: outliers globales de tasa por IQR.",
        "- `outliers_prev_country_iqr.csv`: outliers globales de prev_soob por IQR.",
        "",
        "_Nota_: estos outliers son **indicativos**. Revisar contra fuente MSPAS."
    ]
    write_summary("\n".join(md))
    print(f">> Validación completada. Reportes en {OUT_DIR}")

if __name__ == "__main__":
    main()
