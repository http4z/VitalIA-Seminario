# scripts/generar_historial_clinico.py
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "procesado"
OUT_DIR = ROOT / "data" / "fuente"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BASE = PROC / "base_municipal.parquet"

def load_priors_recent() -> pd.DataFrame:
    if not BASE.exists():
        raise FileNotFoundError("No existe data/procesado/base_municipal.parquet. Ejecuta primero: python -m src.data_pipeline")
    df = pd.read_parquet(BASE)
    pri = (
        df.sort_values("anio")
          .groupby(["dep_key","mun_key","key","departamento","municipio"], as_index=False)
          .agg({"prev_soob":"last","tasa_diabetes":"last","pob_total":"last","pob_h":"last","pob_m":"last"})
    )
    pri["p_male"] = (pri["pob_h"] / (pri["pob_h"] + pri["pob_m"])).fillna(0.5).clip(0.35, 0.65)
    pri["prev_soob"] = pd.to_numeric(pri["prev_soob"], errors="coerce").fillna(0.0).clip(0,1)
    pri["tasa_diabetes"] = pd.to_numeric(pri["tasa_diabetes"], errors="coerce").fillna(0.01).clip(0,0.2)
    return pri

def tn(mean, sd, lo, hi, size):
    x = np.random.normal(mean, sd, size)
    return np.clip(x, lo, hi)

def simulate_population(pri: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    w = pri["pob_total"].fillna(1).values
    w = w / w.sum()
    idx = rng.choice(len(pri), size=n, replace=True, p=w)
    block = pri.iloc[idx].reset_index(drop=True)

    # --- sexo, edad ---
    sexo = np.where(rng.random(n) < block["p_male"].values, "H", "M")
    edad = np.where(sexo=="H", tn(42,15,18,85,n), tn(41,15,18,85,n)).round().astype(int)

    # --- estilo de vida / antecedentes (probabilidades base + correlaciones suaves) ---
    p_act = np.clip(0.45 + 0.10*(sexo=="M") - 0.20*(block["prev_soob"].values-0.30), 0.15, 0.80)
    p_fru = np.clip(0.50 + 0.10*(sexo=="M") - 0.20*(block["prev_soob"].values-0.30), 0.20, 0.85)
    act_fisica = (rng.random(n) < p_act).astype(int)
    frutas_diario = (rng.random(n) < p_fru).astype(int)

    bmi_h = tn(26.0, 4.0, 18.0, 45.0, n)
    bmi_m = tn(27.0, 4.2, 18.0, 45.0, n)
    base_bmi = np.where(sexo=="H", bmi_h, bmi_m)
    imc = np.clip(base_bmi + 3.0*(block["prev_soob"].values-0.35) - 1.2*act_fisica - 0.6*frutas_diario, 18.0, 45.0)

    p_med_hta = np.clip(0.10 + 0.006*(edad-40) + 0.02*(imc-27), 0.05, 0.60)
    medic_hta = (rng.random(n) < p_med_hta).astype(int)

    p_glu_prev = np.clip(0.05 + 0.004*(edad-40) + 0.02*(imc-27) + 0.10*(block["tasa_diabetes"].values/0.02), 0.03, 0.55)
    glucosa_alta_previa = (rng.random(n) < p_glu_prev).astype(int)

    # historia familiar
    # ninguno ~62%, parientes 2º grado ~25%, 1º grado ~13% (ajustamos por tasa mun.)
    base_hist = rng.random(n)
    fam_diabetes = np.where(
        base_hist < (0.62 - 0.10*(block["tasa_diabetes"].values/0.02)),
        "ninguno",
        np.where(base_hist < (0.62 + 0.25), "parientes_segundo", "primer_grado")
    )

    # --- glucosa y HbA1c, correlación + efecto de estilo de vida y antecedentes ---
    # ayunas ~70% de las veces
    ayunas = (rng.random(n) < 0.70).astype(int)

    # prob. de componente (normal, prediab, diab) base + ajustes por priors y factores
    td = block["tasa_diabetes"].values
    risk_bump = (
        0.04*medic_hta + 0.05*glucosa_alta_previa + 0.03*(fam_diabetes=="parientes_segundo") + 0.07*(fam_diabetes=="primer_grado")
        - 0.03*act_fisica - 0.02*frutas_diario
    )
    p_diab = np.clip(0.06 + 0.8*td + risk_bump, 0.01, 0.35)
    p_pred = np.clip(0.12 + 0.5*td + 0.5*risk_bump, 0.06, 0.40)
    p_norm = np.clip(1.0 - (p_diab + p_pred), 0.45, 0.9)

    comp = rng.random(n)
    glu = np.empty(n)
    
    # distribuciones por ayuno/azar para que los cortes tengan sentido
    # Ayuno: normal 95±10, prediab 110±10, diab 150±25
    # No ayuno: normal 110±18, prediab 140±20, diab 230±35
    mask_norm = comp < p_norm
    mask_pred = (comp >= p_norm) & (comp < p_norm + p_pred)
    mask_diab = ~ (mask_norm | mask_pred)

    # ayuno
    a = ayunas==1
    nA = ayunas==0

    glu[mask_norm & a] = rng.normal(95, 10, (mask_norm & a).sum())
    glu[mask_pred & a] = rng.normal(110, 10, (mask_pred & a).sum())
    glu[mask_diab & a] = rng.normal(150, 25, (mask_diab & a).sum())

    glu[mask_norm & nA] = rng.normal(110, 18, (mask_norm & nA).sum())
    glu[mask_pred & nA] = rng.normal(140, 20, (mask_pred & nA).sum())
    glu[mask_diab & nA] = rng.normal(230, 35, (mask_diab & nA).sum())

    glu = np.clip(glu, 60, 400)

    # HbA1c correlacionada con glucosa
    hba1c = 4.8 + 0.018*(glu - 70) + rng.normal(0, 0.35, n)
    hba1c = np.clip(hba1c, 4.5, 13.5)

    # etiquetas
    y_obesidad = (imc >= 30.0).astype(int)
    y_diabetes = (
        ((ayunas==1) & (glu >= 126.0)) |
        ((ayunas==0) & (glu >= 200.0)) |
        (hba1c >= 6.5)
    ).astype(int)

    df = pd.DataFrame({
        "departamento": block["departamento"].astype(str).values,
        "municipio": block["municipio"].astype(str).values,
        "sexo": np.where(sexo=="H","H","M"),
        "edad": edad,
        "imc": np.round(imc, 1),
        "glucosa": np.round(glu, 1),
        "hba1c": np.round(hba1c, 2),
        "ayunas": ayunas.astype(int),
        "act_fisica": act_fisica.astype(int),
        "frutas_diario": frutas_diario.astype(int),
        "medic_hta": medic_hta.astype(int),
        "glucosa_alta_previa": glucosa_alta_previa.astype(int),
        "fam_diabetes": fam_diabetes.astype(str),
        "y_diabetes": y_diabetes.astype(int),
        "y_obesidad": y_obesidad.astype(int),
        "es_prediabetes": (
            ((ayunas==1) & (glu>=100) & (glu<=125)) | ((ayunas==0) & False) | ((hba1c>=5.7) & (hba1c<=6.4))
        ).astype(int)
    })
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    pri = load_priors_recent()
    df = simulate_population(pri, args.n, args.seed)
    out = OUT_DIR / "clinico_entrenamiento.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(">> Archivo generado:", out)
    print(f">> Filas: {len(df):,}")
    print(f">> Prevalencia simulada Obesidad: {df['y_obesidad'].mean()*100:.1f}% | Diabetes: {df['y_diabetes'].mean()*100:.1f}%")
    print(">> Columnas:", ", ".join(df.columns))

if __name__ == "__main__":
    main()
