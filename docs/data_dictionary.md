# Diccionario de Datos - VitalIA (base_municipal)

| Columna | Tipo | Descripción |
|----------------|--------|-------------|
| departamento | str | **Nombre** del departamento |
| municipio | str | Nombre del municipio |
| anio | int | Año del registro (2015-2030) |
| pob_total | int | Población total municipio-año |
| pob_h | int | Población hombres municipio-año |
| pob_m | int | Población mujeres municipio-año |
| prev_soob | float | Prevalencia combinada Sobrepeso+Obesidad (0-1). Base 2024 replicada |
| tasa_diabetes | float | Tasa de diabetes (casos/población), con prior municipal si se activó |
| dep_key | str | Departamento normalizado |
| mun_key | str | Municipio normalizado |
| key | str | 'DEPTO|MUNICIPIO' normalizado |

- REPLICATE_PREVALENCES_ALL_YEARS=True
- REPLICATE_DIABETES_ALL_YEARS_IF_SPARSE=True
- Nota: el CSV de prevalencias no trae obesidad pura; prev_soob es Sobrepeso+Obesidad.