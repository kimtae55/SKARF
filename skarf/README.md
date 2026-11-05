# SKARF Python package

This is the single importable SKARF package. The public API is exported by
`__init__.py`. Install this folder independently with `pip install ./skarf`
from its parent directory, or `pip install .` from inside the folder.

```python
from skarf import build, fit_random_survival_forest, fit_knowledge_random_survival_forest

# X_tr, X_te: numeric matrices; T_tr: follow-up times; E_tr: event indicators.
# feature_names must match the columns of both matrices and the evidence scores.
evidence = build(
    dataset="ADNI", csv_path="path/to/cohort.csv",
    provider="openai", model="YOUR_SUPPORTED_MODEL_ID",
)
scores = evidence.score()

rsf = fit_random_survival_forest(X_tr, T_tr, E_tr, feature_names)
model = fit_knowledge_random_survival_forest(
    X_tr, T_tr, E_tr, feature_names, scores,
    empirical_method="logrank",  # or "cox" for continuous predictors
    pvalue_adjustment="bh",      # or "none"
    cv=5,
)
print(model.lambda_)
risk = model.predict_risk(X_te)
survival = model.predict_survival(X_te, times)
```

The default uses in-bag log-rank tests, BH-adjusted p-values, and five-fold
training-only cross-validation for the additive literature weight. Cox mode
uses univariate Cox score tests for continuous features; categorical features
retain multigroup log-rank tests. Tree split selection always uses log-rank.
Set `categorical_features` to feature names or indices to identify categorical
columns explicitly. The `build` call also accepts cohort-exclusion and
publication-date filters.

| Module | Responsibility |
| --- | --- |
| `literature.py` | `build(...)`: cached retrieval, verification, and evidence scores |
| `pubmed.py`, `filters.py` | PubMed queries and cohort/date exclusions |
| `llm_verification.py`, `knowledge_scores.py` | Source-linked claim decisions and manuscript score |
| `forest.py`, `empirical.py`, `nodewise.py` | RSF/SKARF fitting, five-fold lambda CV, Cox/log-rank weights, predictions |
| `dataset_registry.py`, `resources/` | Bundled dataset definitions and feature annotations |

No patient-level observations, API keys, or experimental results are bundled.
Provide a cohort CSV through `build(..., csv_path=...)` and a numeric training
matrix plus survival outcomes to the fit helpers. This folder includes its own
`pyproject.toml`, so it can be committed and installed on its own.
