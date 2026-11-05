# SKARF

SKARF is a knowledge-augmented random survival forest for right-censored biomedical prediction. It retrieves PubMed abstracts, verifies feature–outcome claims with an LLM, and combines literature scores with bootstrap-specific empirical survival scores. Literature changes candidate-variable proposal probabilities; observed survival outcomes determine the log-rank tree splits.

## Installation

```bash
git clone <repo-url>
cd KASurv
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Set the key for the selected LLM provider before building knowledge scores:

```bash
export OPENAI_API_KEY="<openai-api-key>"        
```

For Anthropic, set `ANTHROPIC_API_KEY` instead. The public package does not require Neo4j.

## Public Python API

```python
from skarf import (
    DEFAULT_LAMBDA_GRID, SKARF, build, fit_random_survival_forest,
    fit_knowledge_random_survival_forest,
)

# X_tr/X_te: finite numeric feature matrices in the same column order.
# T_tr: observed follow-up times; E_tr: event indicators (1 event, 0 censor).
rsf = fit_random_survival_forest(
    X_tr, T_tr, E_tr, feature_names, n_estimators=50,
)

evidence = build(
    dataset="ADNI", provider="openai", model="YOUR_SUPPORTED_MODEL_ID",
    reasoning_effort="high",  # only for models supporting this setting
    exclude_cohort_mentions=True, published_until="2019-12-31",
    csv_path="path/to/adni_features.csv",
)
feature_scores = evidence.score()

skarf = fit_knowledge_random_survival_forest(
    X_tr, T_tr, E_tr, feature_names, feature_scores,
    lambda_grid=DEFAULT_LAMBDA_GRID, cv=5, n_estimators=50,
    empirical_method="logrank", pvalue_adjustment="bh",
)
print(skarf.lambda_, skarf.cv_results_)
risk = skarf.predict_risk(X_te)
survival = skarf.predict_survival(X_te, times)
```

The default lambda grid is `0, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1`. Lambda is selected using **training-only five-fold cross-validation**: highest mean C-index, with lower mean IBS breaking ties. If lambda was already selected using training data, pass `lambda_weight=<value>` to fit once without repeating CV. Both fitted objects provide `predict_risk`, `predict_survival(X, times)`, and scikit-survival-style `predict` and `predict_survival_function` methods.

The empirical association test is selectable without changing the survival-tree split criterion:

```python
# Manuscript default: in-bag log-rank p-values with BH adjustment.
default_model = SKARF(knowledge_scores=feature_scores)

# Sensitivity option: univariate Cox score tests for continuous predictors;
# categorical predictors still use a multigroup log-rank test.
cox_model = SKARF(
    knowledge_scores=feature_scores,
    empirical_method="cox",
    pvalue_adjustment="bh",
    categorical_features=["pathologic_stage", "sex"],
)
```

`empirical_method` accepts `"logrank"` (default) or `"cox"`. `pvalue_adjustment` accepts `"bh"` (default) or `"none"`, permitting all four empirical-weighting ablation configurations. In Cox mode, the original continuous values enter a univariate Cox score test with Breslow handling of tied event times. For encoded categorical predictors, the empirical test remains multigroup log-rank. Pass `categorical_features` as column names or indices to identify them explicitly; when omitted, the original heuristic treats features with at most 12 distinct integer-coded levels as categorical. All modes continue to select survival-tree splits with the standard log-rank criterion.

`build` (also available as `build_knowledge`) stores `config.json`, `retrieval.json`, `verification.json`, and `knowledge_scores.json` in its output directory. Completed verification responses are reused on restart. Use `force_retrieval=True` or `force_verification=True` to refresh a stage. PubMed retrieval is limited by `pubmed_retmax` (default 50 per feature); the first `max_articles` retrieved abstracts per feature (default 50) are sent to the verifier. Set both limits for broader coverage, or lower `max_articles` to control API cost.

The optional literature filters are `exclude_cohort_mentions=True`, `cohort_terms=[...]`, `published_from="YYYY-MM-DD"`, and `published_until="YYYY-MM-DD"`. Cohort filtering excludes explicit cohort names in titles and abstracts. Publication-date bounds are inclusive. Articles with missing dates or month/year-only dates that cannot be placed wholly inside the requested interval are excluded. The same filters are applied to PubMed queries and checked again against fetched records. For a custom cohort name, pass `cohort_terms` with `exclude_cohort_mentions=True`.

`SKARF` also supports the scikit-survival estimator interface: `fit(X, y)`, `predict(X)`, `predict_survival_function(X)`, `predict_cumulative_hazard_function(X)`, and `score(X, y)`. Each bootstrap tree computes empirical p-values from its in-bag observations using the selected association test and adjustment, transforms them to max-normalized `-log(p)` or `-log(q)` scores, and adds the fixed knowledge scores. The forest samples candidate variables without replacement at each node from weights `z_bj + lambda * s_j`, then uses the standard log-rank split criterion. Ensemble survival is `exp(-mean cumulative hazard)`.

All importable code and built-in dataset metadata live in the single `skarf/` folder. Patient-level CSV files are intentionally separate; pass `csv_path` when building literature evidence outside this repository. The built-in metadata covers the supported datasets, while the forest estimator accepts any numeric feature matrix and structured survival outcomes.

## Package layout

| File | Role |
| --- | --- |
| `skarf/literature.py` | Public `build` orchestration and resumable evidence artifacts |
| `skarf/pubmed.py`, `filters.py`, `dataset_registry.py` | PubMed retrieval, optional literature filters, dataset aliases |
| `skarf/llm_verification.py`, `knowledge_scores.py` | LLM claim verification and manuscript knowledge-score formula |
| `skarf/forest.py`, `empirical.py`, `nodewise.py` | RSF/SKARF fit helpers, in-bag Cox or log-rank weights, weighted survival trees |
| `skarf/resources/` | Bundled dataset configurations and feature annotations; no patient data |
| `examples/legacy/` | Historical graph, benchmark, split, and audit code retained for reproducibility |

The historical graph-backed workflow and its instructions are under `examples/legacy/`; they are not part of the installed SKARF package.
