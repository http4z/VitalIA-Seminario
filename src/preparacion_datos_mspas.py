# src/preparacion_datos_mspas.py
from __future__ import annotations
import re, json
from pathlib import Path
from typing import List, Optional, Tuple, Dict

import pandas as pd
import numpy as np

# Usar utilidades centralizadas
from VitalIA.src.vitalia_core import strip_accents_upper, make_key

# ---------- Paths ----------
ROOT = Path(__file__).resolve().parents[1]
DATA_SRC = ROOT / "data" / "fuente"
DATA_OUT = ROOT / "data" / "procesado"
DOCS_OUT = ROOT / "docs"
LOOKUPS = DATA_OUT / "lookups"
ASSETS_MAPS = ROOT / "assets" / "maps"
MUNIS_JSON = ASSETS_MAPS / "munis.json"  

FILENAME_CRONICAS = "Data Inicial - Enfermedades Crónicas.csv"
FILENAME_SO_OB = "Data Inicial - Prevalencias SO y Obesidad.csv"
FILENAME_POB_T = "Población Total Proyectada Por Municipio 2015 - 2030.csv"
FILENAME_POB_H = "Población Hombres Proyectada Por Municipio 2015 - 2030.csv"
FILENAME_POB_M = "Población Mujeres Proyectada Por Municipio 2015 - 2030.csv"

# Priors 2024 -> todos los años (prevalencias)
REPLICATE_PREVALENCES_ALL_YEARS = True
# Si hay pocos años con casos de diabetes, replicar tasa a todos los años (prior municipal)
REPLICATE_DIABETES_ALL_YEARS_IF_SPARSE = True

# ---------- Utils ----------
def ensure_dirs():
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    LOOKUPS.mkdir(parents=True, exist_ok=True)
    DOCS_OUT.mkdir(parents=True, exist_ok=True)

def read_csv_robust(path: Path) -> pd.DataFrame:
    encs = ["utf-8-sig","utf-8","latin-1"]
    seps = [",",";","\t","|"]
    last = None
    if not path.exists():
        raise FileNotFoundError(path)
    for e in encs:
        try:
            df = pd.read_csv(path, encoding=e)
            if df.shape[1] >= 2:
                return df
        except Exception as ex:
            last = ex
        for s in seps:
            try:
                df = pd.read_csv(path, encoding=e, sep=s)
                if df.shape[1] >= 2:
                    return df
            except Exception as ex:
                last = ex
    raise RuntimeError(f"No pude leer {path.name}: {last}")

def find_col(df: pd.DataFrame, patterns: List[str]) -> Optional[str]:
    for p in patterns:
        rgx = re.compile(p, re.IGNORECASE)
        for c in df.columns:
            if rgx.search(str(c)):
                return c
    return None

def detect_year_columns(df: pd.DataFrame) -> List[str]:
    out = []
    for c in df.columns:
        m = re.search(r"(19\d{2}|20\d{2}|2100)", str(c))
        if m:
            out.append(c)
    return out

def wide_years_to_long(df: pd.DataFrame, id_cols: List[str]) -> pd.DataFrame:
    years = detect_year_columns(df)
    if not years:
        c_year = find_col(df, [r"anio", r"año", r"year"])
        if c_year:
            return df.rename(columns={c_year:"anio"})
        return df
    rename = {}
    for c in years:
        y = re.search(r"(19\d{2}|20\d{2}|2100)", str(c))
        if y:
            rename[c] = y.group(1)
    df2 = df.rename(columns=rename)
    long_df = df2.melt(id_vars=id_cols, value_vars=list(rename.values()), var_name="anio", value_name="valor")
    long_df["anio"] = pd.to_numeric(long_df["anio"], errors="coerce").astype("Int64")
    return long_df

def parse_number_series(s: pd.Series) -> pd.Series:
    s = s.astype(str)
    has_dot = s.str.contains(r"\.")
    has_com = s.str.contains(r",")
    both = has_dot & has_com
    only_dot = has_dot & ~has_com
    only_com = has_com & ~has_dot
    out = s.copy()
    out.loc[both] = out.loc[both].str.replace(r"\.", "", regex=True).str.replace(",", ".", regex=False)
    out.loc[only_dot] = out.loc[only_dot].str.replace(r"\.", "", regex=True)
    out.loc[only_com] = out.loc[only_com].str.replace(r",", "", regex=True)
    out = out.str.replace("%","", regex=False)
    out = out.str.replace(r"[^\d\.]", "", regex=True).replace({"": np.nan})
    return pd.to_numeric(out, errors="coerce")

# ---------- Lookup Geo (munis.json) ----------
def load_muni_lookup() -> Tuple[Dict[str, dict], Dict[str, dict]]:
    """ Retorna:
    - muni_by_id: {'1001': {'Municipio': 'MAZATENANGO', 'Departamento':'SUCHITEPEQUEZ','id_depto':'10'}}
    - muni_by_name_norm: {'MAZATENANGO': {...}, ...}
    """
    muni_by_id, muni_by_name_norm = {}, {}
    try:
        with open(MUNIS_JSON, "r", encoding="utf-8") as f:
            topo = json.load(f)
        obj = topo["objects"][list(topo["objects"].keys())[0]]
        for g in obj["geometries"]:
            p = g.get("properties", {})
            mid = str(p.get("id", "")).strip()
            mnom = str(p.get("Municipio") or p.get("municipio") or "").strip()
            dnom = str(p.get("Departamento") or "").strip()
            d_id = str(p.get("id_depto") or "").strip()
            if not mid:
                continue
            rec = {"Municipio": mnom, "Departamento": dnom, "id_depto": d_id}
            muni_by_id[mid] = rec
            if mnom:
                muni_by_name_norm[strip_accents_upper(mnom)] = rec
    except Exception as ex:
        print(f">> Aviso: no se pudo cargar {MUNIS_JSON}: {ex}")
    return muni_by_id, muni_by_name_norm

# ---------- Población ----------
def load_population(path: Path, sexo: str) -> pd.DataFrame:
    """ Corrige el caso en que el archivo trae 'Departamento' con CÓDIGO DE MUNICIPIO (p.ej. 1001). """
    df = read_csv_robust(path)
    col_dep = find_col(df, [r"depto", r"depart", r"^dep$", r"^dpto", r"codigo.*dep|cod.*dep"])
    col_mun = find_col(df, [r"muni", r"municip"])

    if not col_dep or not col_mun:
        cols = list(df.columns)
        col_dep, col_mun = cols[0], cols[1]

    df_long = wide_years_to_long(df, id_cols=[col_dep, col_mun])
    df_long = df_long.rename(columns={col_dep:"departamento", col_mun:"municipio", "valor":"pob"})
    df_long["pob"] = parse_number_series(df_long["pob"])

    dep_values = df_long["departamento"].astype(str).str.strip()
    looks_like_muni_code = dep_values.str.match(r"^\d{3,4}$").all() and dep_values.nunique() > 22
    if looks_like_muni_code:
        muni_by_id, _ = load_muni_lookup()
        if not muni_by_id:
            print(">> Aviso: 'departamento' parece código de municipio, pero no pude cargar munis.json. Se dejará tal cual.")
        else:
            dep_names = []
            mun_names = []
            missing = set()
            for code in dep_values:
                rec = muni_by_id.get(str(code))
                if rec:
                    dep_names.append(rec["Departamento"] or str(code))
                    mun_names.append(rec["Municipio"] or "")
                else:
                    dep_names.append(str(code)); mun_names.append(np.nan); missing.add(str(code))
            if missing:
                Path(LOOKUPS).mkdir(parents=True, exist_ok=True)
                pd.Series(sorted(list(missing))).to_csv(LOOKUPS / "municipios_codigo_sin_match.csv", index=False, header=["id_muni_sin_match"])
            df_long["departamento"] = dep_names
            needs_fix_mun = df_long["municipio"].astype(str).str.fullmatch(r"\d{3,4}").fillna(False)
            df_long.loc[needs_fix_mun, "municipio"] = np.array(mun_names)[needs_fix_mun.values]

    # claves canónicas
    df_long["dep_key"] = df_long["departamento"].map(strip_accents_upper)
    df_long["mun_key"] = df_long["municipio"].map(strip_accents_upper)
    df_long["key"] = df_long.apply(lambda r: make_key(r["departamento"], r["municipio"]), axis=1)
    df_long["sexo_flag"] = sexo.upper()[0]
    return df_long[["departamento","municipio","dep_key","mun_key","key","anio","sexo_flag","pob"]]

def build_population_base() -> pd.DataFrame:
    print(">> Cargando población Total/Hombres/Mujeres...")
    pob_t = load_population(DATA_SRC / FILENAME_POB_T, "T")
    pob_h = load_population(DATA_SRC / FILENAME_POB_H, "H")
    pob_m = load_population(DATA_SRC / FILENAME_POB_M, "M")
    allp = pd.concat([pob_t, pob_h, pob_m], ignore_index=True)
    print(f" Población registros: {len(allp):,}")
    pivot = (allp.pivot_table(
        index=["departamento","municipio","dep_key","mun_key","key","anio"],
        columns="sexo_flag", values="pob", aggfunc="sum")
        .reset_index().rename(columns={"T":"pob_total","H":"pob_h","M":"pob_m"}))
    for c in ["pob_total","pob_h","pob_m"]:
        if c not in pivot.columns:
            pivot[c] = np.nan
        pivot[c] = pd.to_numeric(pivot[c], errors="coerce")
    mask_fix = pivot["pob_total"].isna() | (pivot["pob_total"] == 0)
    pivot.loc[mask_fix, "pob_total"] = pivot.loc[mask_fix, ["pob_h","pob_m"]].sum(axis=1, skipna=True)
    return pivot

# ---------- Prevalencias: Sobrepeso + Obesidad (prev_soob) ----------
def load_prevalences(path: Path) -> pd.DataFrame:
    df = read_csv_robust(path)
    c_dep = find_col(df, [r"^Departamento\s*$"])
    c_mun = find_col(df, [r"^Municipio$"])
    c_soob = find_col(df, [r"Prevalencia[_\s]Sobrepeso"])
    c_codm = find_col(df, [r"C[oó]digo[_\s]*municipio|Codigo[_\s]*municipio"])
    if not c_dep: c_dep = "Departamento"
    if not c_mun: c_mun = "Municipio"
    df = df.rename(columns={c_dep:"departamento", c_mun:"municipio"})
    if c_soob: df = df.rename(columns={c_soob:"prev_soob"})
    if c_codm: df = df.rename(columns={c_codm:"cod_mun"})
    if "prev_soob" not in df.columns:
        df["prev_soob"] = np.nan
    df["prev_soob"] = parse_number_series(df["prev_soob"])
    if df["prev_soob"].dropna().gt(1).any():
        df["prev_soob"] = df["prev_soob"] / 100.0
    df["anio"] = 2024
    df["dep_key"] = df["departamento"].map(strip_accents_upper)
    df["mun_key"] = df["municipio"].map(strip_accents_upper)
    df["key"] = df.apply(lambda r: make_key(r["departamento"], r["municipio"]), axis=1)
    keep = ["departamento","municipio","dep_key","mun_key","key","anio","prev_soob"]
    if "cod_mun" in df.columns:
        keep.append("cod_mun")
    return df[keep]

# ---------- Enfermedades Crónicas -> tasa_diabetes ----------
def load_cronicas(path: Path) -> pd.DataFrame:
    df = read_csv_robust(path)
    c_anio = find_col(df, [r"^Año$","anio","year"])
    c_dep = find_col(df, [r"^Departamento\s*$"])
    c_mun = find_col(df, [r"^Municipio$"])
    c_cie = find_col(df, [r"^CIE10$"])
    c_dx = find_col(df, [r"^Diagn[oó]stico$"])
    c_cnt = find_col(df, [r"^Cantidad\s*Total$"])
    if not c_dep: c_dep = [c for c in df.columns if strip_accents_upper(c)=="DEPARTAMENTO"][0]
    if not c_mun: c_mun = "Municipio"
    if not c_anio: c_anio = "Año"
    if not c_cnt: c_cnt = "Cantidad Total"
    df = df.rename(columns={c_dep:"departamento", c_mun:"municipio", c_anio:"anio", c_cnt:"cantidad_total"})
    if c_cie: df = df.rename(columns={c_cie:"cie10"})
    if c_dx:  df = df.rename(columns={c_dx:"diagnostico"})

    def is_diabetes(row) -> bool:
        cie = strip_accents_upper(row.get("cie10",""))
        dx = strip_accents_upper(row.get("diagnostico",""))
        cie_flag = bool(re.search(r"\bE[: ]?1[0-4]\b", cie))
        dx_flag = "DIAB" in dx
        return cie_flag or dx_flag

    df["is_diab"] = df.apply(is_diabetes, axis=1)
    df["anio"] = pd.to_numeric(df["anio"], errors="coerce").astype("Int64")
    df["cantidad_total"] = parse_number_series(df["cantidad_total"])
    diab = (df[df["is_diab"]]
            .groupby(["anio","departamento","municipio"], as_index=False)["cantidad_total"].sum()
            .rename(columns={"cantidad_total":"casos_diabetes"}))
    diab["dep_key"] = diab["departamento"].map(strip_accents_upper)
    diab["mun_key"] = diab["municipio"].map(strip_accents_upper)
    diab["key"] = diab.apply(lambda r: make_key(r["departamento"], r["municipio"]), axis=1)
    return diab[["anio","departamento","municipio","dep_key","mun_key","key","casos_diabetes"]]

# ---------- Merge + Cobertura ----------
def merge_all(pop_base: pd.DataFrame) -> pd.DataFrame:
    print(">> Cargando prevalencias SO+OB (2024)...")
    prev = load_prevalences(DATA_SRC / FILENAME_SO_OB)
    if REPLICATE_PREVALENCES_ALL_YEARS:
        years = pop_base["anio"].dropna().unique()
        base = prev.drop(columns=["anio"]).copy()
        prev = pd.concat([base.assign(anio=int(y)) for y in years], ignore_index=True)

    print(">> Cargando Enfermedades Crónicas (diabetes -> tasa)...")
    diab = load_cronicas(DATA_SRC / FILENAME_CRONICAS)

    # 1) Merge exacto
    df = pop_base.merge(prev[["key","anio","prev_soob"]], on=["key","anio"], how="left", validate="m:m")

    # 2) Fallback 
    missing_prev = df["prev_soob"].isna()
    if missing_prev.any():
        prev_counts = prev.groupby(["mun_key"]).agg(keys=("key","nunique")).reset_index()
        uniques = prev_counts[prev_counts["keys"]==1]["mun_key"]
        prev_uni = prev[prev["mun_key"].isin(uniques)].drop_duplicates(subset=["mun_key","anio"])[["mun_key","anio","prev_soob"]]
        df = df.merge(prev_uni, on=["mun_key","anio"], how="left", suffixes=("","_mun"))
        fill_so = df["prev_soob"].isna() & df["prev_soob_mun"].notna()
        df.loc[fill_so, "prev_soob"] = df.loc[fill_so, "prev_soob_mun"]
        df = df.drop(columns=["prev_soob_mun"])
        amb_munis = prev_counts[prev_counts["keys"]>1]["mun_key"]
        if len(amb_munis) > 0:
            prev[prev["mun_key"].isin(amb_munis)][["departamento","municipio","mun_key","key"]].drop_duplicates() \
                .to_csv(LOOKUPS / "municipios_ambiguos_prevalencias.csv", index=False, encoding="utf-8-sig")

    # 3) Diabetes: unir por key+año y fallback por mun_key+año
    df = df.merge(diab[["key","anio","casos_diabetes"]], on=["key","anio"], how="left", validate="m:m")
    missing_diab = df["casos_diabetes"].isna()
    if missing_diab.any():
        diab_counts = diab.groupby(["mun_key"]).agg(keys=("key","nunique")).reset_index()
        uniques_d = diab_counts[diab_counts["keys"]==1]["mun_key"]
        diab_uni = diab[diab["mun_key"].isin(uniques_d)].drop_duplicates(subset=["mun_key","anio"])[["mun_key","anio","casos_diabetes"]]
        df = df.merge(diab_uni, on=["mun_key","anio"], how="left", suffixes=("","_mun"))
        fill_d = df["casos_diabetes"].isna() & df["casos_diabetes_mun"].notna()
        df.loc[fill_d, "casos_diabetes"] = df.loc[fill_d, "casos_diabetes_mun"]
        df = df.drop(columns=["casos_diabetes_mun"])

    # 4) Tasa diabetes (y prior municipal si aplica)
    if REPLICATE_DIABETES_ALL_YEARS_IF_SPARSE:
        df["tasa_diabetes"] = np.where(
            df["casos_diabetes"].notna() & df["pob_total"].notna() & (df["pob_total"]>0),
            df["casos_diabetes"] / df["pob_total"], np.nan
        )
        prior = (df.sort_values("anio")
                   .groupby(["dep_key","mun_key"], as_index=False)["tasa_diabetes"].last()
                   .rename(columns={"tasa_diabetes":"tasa_diabetes_prior"}))
        df = df.merge(prior, on=["dep_key","mun_key"], how="left")
        df["tasa_diabetes"] = df["tasa_diabetes"].fillna(df["tasa_diabetes_prior"])
        df = df.drop(columns=["tasa_diabetes_prior"])
    else:
        df["tasa_diabetes"] = np.where(
            df["casos_diabetes"].notna() & df["pob_total"].notna() & (df["pob_total"]>0),
            df["casos_diabetes"] / df["pob_total"], np.nan
        )
        df = df.drop(columns=["casos_diabetes"])

    # 5) Asegura que prev_soob esté en proporción (0-1)
    df["prev_soob"] = pd.to_numeric(df["prev_soob"], errors="coerce")
    df["prev_soob"] = np.where(df["prev_soob"].gt(1.0), df["prev_soob"]/100.0, df["prev_soob"])

    # 6) Cobertura
    cov_prev = 100 * (~df["prev_soob"].isna()).mean()
    cov_diab = 100 * (~df["tasa_diabetes"].isna()).mean()
    print(f" Cobertura Prevalencias SO+OB: {cov_prev:.1f}%")
    print(f" Cobertura Tasa Diabetes: {cov_diab:.1f}%")

    order = ["departamento","municipio","anio","pob_total","pob_h","pob_m",
             "prev_soob","tasa_diabetes","dep_key","mun_key","key"]
    return df[order].sort_values(["departamento","municipio","anio"]).reset_index(drop=True)

# ---------- Reportes ----------
def build_data_dictionary(df: pd.DataFrame) -> str:
    lines = [
        "# Diccionario de Datos - VitalIA (base_municipal)",
        "",
        "| Columna | Tipo | Descripción |",
        "|----------------|--------|-------------|",
        "| departamento | str | **Nombre** del departamento |",
        "| municipio | str | Nombre del municipio |",
        "| anio | int | Año del registro (2015-2030) |",
        "| pob_total | int | Población total municipio-año |",
        "| pob_h | int | Población hombres municipio-año |",
        "| pob_m | int | Población mujeres municipio-año |",
        "| prev_soob | float | Prevalencia combinada Sobrepeso+Obesidad (0-1). Base 2024 replicada |",
        "| tasa_diabetes | float | Tasa de diabetes (casos/población), con prior municipal si se activó |",
        "| dep_key | str | Departamento normalizado |",
        "| mun_key | str | Municipio normalizado |",
        "| key | str | 'DEPTO|MUNICIPIO' normalizado |",
        "",
        f"- REPLICATE_PREVALENCES_ALL_YEARS={REPLICATE_PREVALENCES_ALL_YEARS}",
        f"- REPLICATE_DIABETES_ALL_YEARS_IF_SPARSE={REPLICATE_DIABETES_ALL_YEARS_IF_SPARSE}",
        "- Nota: el CSV de prevalencias no trae obesidad pura; prev_soob es Sobrepeso+Obesidad.",
    ]
    return "\n".join(lines)

def build_data_quality_report(df: pd.DataFrame) -> str:
    total_rows = len(df)
    muni_count = df[["dep_key","mun_key"]].drop_duplicates().shape[0]
    years = sorted(df["anio"].dropna().unique().tolist())
    nulls = df.isna().sum().sort_values(ascending=False)
    null_lines = ["| Columna | Nulos | % |","|---------|-------|---|"]
    for c, n in nulls.items():
        pct = (n/total_rows)*100 if total_rows else 0
        null_lines.append(f"| {c} | {n} | {pct:.2f}% |")
    lines = [
        "# Data Quality - VitalIA (base_municipal)",
        "",
        f"- Filas totales: **{total_rows:,}**",
        f"- Municipios únicos: **{muni_count:,}**",
        f"- Años cubiertos: **{', '.join(map(str, years))}**",
        "",
        "## Nulos por columna",
        *null_lines,
    ]
    return "\n".join(lines)

def export_artifacts(df: pd.DataFrame):
    ensure_dirs()
    df_out = df.copy()
    for c in ["pob_total","pob_h","pob_m"]:
        df_out[c] = df_out[c].round().astype("Int64")
    df_out.to_parquet(DATA_OUT / "base_municipal.parquet", index=False)
    df_out.to_csv(DATA_OUT / "base_municipal.csv", index=False, encoding="utf-8-sig")

    features = (df_out.sort_values("anio")
        .groupby(["dep_key","mun_key","key","departamento","municipio"], as_index=False)
        .agg({"prev_soob":"last","tasa_diabetes":"last", "pob_total":"last","pob_h":"last","pob_m":"last"}))
    features.to_parquet(DATA_OUT / "features_municipales.parquet", index=False)

    cat_muni = df_out[["departamento","municipio","dep_key","mun_key","key"]].drop_duplicates()
    cat_muni.to_csv(LOOKUPS / "catalogo_municipios.csv", index=False, encoding="utf-8-sig")

    (DOCS_OUT / "data_dictionary.md").write_text(build_data_dictionary(df_out), encoding="utf-8")
    (DOCS_OUT / "data_quality.md").write_text(build_data_quality_report(df_out), encoding="utf-8")

    print(f">> Artefactos exportados en: {DATA_OUT}")
    print(f">> Documentación generada en: {DOCS_OUT}")

# ---------- Main ----------
def main():
    print("===========================================")
    print(" VitalIA - Data Pipeline (M1)")
    print("===========================================")
    print(f"Raíz del proyecto: {ROOT}")
    print(f"Entrada: {DATA_SRC}")
    print(f"Salida: {DATA_OUT}")
    print("-------------------------------------------")
    pop_base = build_population_base()
    print(f"Base población: {pop_base.shape}")
    base = merge_all(pop_base)
    print(f"Base unificada final: {base.shape}")
    export_artifacts(base)
    print(">> Pipeline completado.")

if __name__ == "__main__":
    pd.set_option("display.max_columns", 120)
    main()
