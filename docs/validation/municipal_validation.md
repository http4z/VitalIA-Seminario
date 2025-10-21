# Validación municipal (base_municipal)

- Filas: **340**
- Cobertura prev_soob: **98.2%**
- Cobertura tasa_diabetes: **55.0%**

## Archivos generados
- `invalid_prev_soob.csv`: prev_soob fuera de [0,1].
- `invalid_tasa_diabetes.csv`: tasa_diabetes fuera de [0,0.1].
- `invalid_poblacion.csv`: población nula/negativa.
- `outliers_tasa_dep_zscore.csv`: outliers de tasa por departamento (|z|>3.5).
- `outliers_tasa_country_iqr.csv`: outliers globales de tasa por IQR.
- `outliers_prev_country_iqr.csv`: outliers globales de prev_soob por IQR.

_Nota_: estos outliers son **indicativos**. Revisar contra fuente MSPAS.