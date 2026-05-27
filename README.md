# KASurv

Knowledge-augmented survival modeling for structured biomedical datasets.

Supported datasets:
- `ADNI`
- `METABRIC`
- `NKI70`
- `SUPPORT`
- `RHC`

Current feature counts:
- `ADNI`: `99`
- `METABRIC`: `77`
- `NKI70`: `75`
- `SUPPORT`: `42`
- `RHC`: `53`

METABRIC default files now use an explicit reduced feature set:
- all curated clinical variables
- plus `50` randomly sampled mRNA expression variables

Files:
- `data/METABRIC/metabric_baseline_imputed_reduced.csv`
- `data/METABRIC/direct_weights_from_llm_reduced.json`
- `data/METABRIC/metabric_reduced_feature_set.json`

SUPPORT files:
- `data/SUPPORT/support2_original.csv`
- `data/SUPPORT/support_baseline_imputed.csv`
- `data/SUPPORT/direct_weights_from_llm.json`
- `data/SUPPORT/dataset_config.json`

RHC files:
- `data/RHC/rhc_survset_raw.csv`
- `data/RHC/rhc_baseline_imputed.csv`
- `data/RHC/direct_weights_from_llm.json`
- `data/RHC/dataset_config.json`

## Pipeline

1. `Stage 1`: retrieve literature evidence from PubTator3 with PubMed fallback
2. `Stage 2`: canonicalize evidence with a fixed concept bank and constrained LLM output
3. `Stage 3`: build the Neo4j knowledge graph and compute deterministic scores
4. `Stage 4`: fit survival models
5. `Evaluation`: inner-CV tuning plus replicated train/test evaluation

Only `Stage 2` uses an LLM.

## Install

```bash
cd /Users/taehyo/Local_Document/github_repos/KASurv
pip install -e .
```

## Required environment

### LLM

OpenAI:

```bash
export OPENAI_API_KEY='your_key_here'
```

Anthropic:

```bash
export ANTHROPIC_API_KEY='your_key_here'
```

### Neo4j

```bash
export NEO4J_URI='bolt://localhost:7687'
export NEO4J_USERNAME='neo4j'
export NEO4J_PASSWORD='KasurvNeo4j2026!'
export NEO4J_DATABASE='neo4j'
```

## Quick start

### 1. Build one KG

```bash
python examples/main.py build_kg \
  --dataset ADNI \
  --provider openai \
  --model gpt-5.4 \
  --neo4j-password KasurvNeo4j2026!
```

This writes:
- `results/examples/eval/adni/stage1.json`
- `results/examples/eval/adni/stage2_openai.json`
- `results/examples/eval/adni/kg_manifest.json`
- `results/examples/eval/adni/graph/...`

### 2. Fit KASurv models from the saved manifest

```bash
python examples/main.py run_models \
  --manifest results/examples/eval/adni/kg_manifest.json \
  --neo4j-password KasurvNeo4j2026!
```

Optional model subset:

```bash
python examples/main.py run_models \
  --manifest results/examples/eval/adni/kg_manifest.json \
  --neo4j-password KasurvNeo4j2026! \
  --models ka_adaptive_lasso_cox,ka_random_survival_forest
```

## Full evaluation

Use `full_eval` for the actual replicated benchmark-style workflow.

What it does:
- builds or reuses the KG artifacts
- tunes each model family by inner CV
- runs replications for all tuned models
- saves per-model performance and baseline-vs-KA comparisons

### Run the current core datasets

```bash
python examples/main.py full_eval \
  --datasets ADNI,METABRIC,NKI70 \
  --provider openai \
  --model gpt-5.4 \
  --neo4j-password KasurvNeo4j2026!
```

### Run one dataset

```bash
python examples/main.py full_eval \
  --datasets ADNI \
  --provider openai \
  --model gpt-5.4 \
  --neo4j-password KasurvNeo4j2026!
```

### Run SUPPORT

```bash
python examples/main.py full_eval \
  --datasets SUPPORT \
  --provider openai \
  --model gpt-5.4 \
  --neo4j-password KasurvNeo4j2026!
```

### Run RHC

```bash
python examples/main.py full_eval \
  --datasets RHC \
  --provider openai \
  --model gpt-5.4 \
  --neo4j-password KasurvNeo4j2026!
```

### Reuse behavior

By default:
- `Stage 1` is reused if `stage1.json` exists
- `Stage 2` is reused if `stage2_<provider>.json` exists
- tuning files are reused if they exist
- replication files are reused if they are already in the current per-model format

Force recomputation only when needed:

```bash
python examples/main.py full_eval \
  --datasets ADNI,METABRIC,NKI70 \
  --provider openai \
  --model gpt-5.4 \
  --neo4j-password KasurvNeo4j2026! \
  --force-stage1
```

```bash
python examples/main.py full_eval \
  --datasets ADNI,METABRIC,NKI70 \
  --provider openai \
  --model gpt-5.4 \
  --neo4j-password KasurvNeo4j2026! \
  --force-stage2
```

```bash
python examples/main.py full_eval \
  --datasets ADNI,METABRIC,NKI70 \
  --provider openai \
  --model gpt-5.4 \
  --neo4j-password KasurvNeo4j2026! \
  --force-tuning
```

```bash
python examples/main.py full_eval \
  --datasets ADNI,METABRIC,NKI70 \
  --provider openai \
  --model gpt-5.4 \
  --neo4j-password KasurvNeo4j2026! \
  --force-replications
```

## Plot results

Build a combined summary from the existing `eval/` and `benchmark/` folders, then generate figures:

```bash
python examples/main.py plot_results
```

Optional explicit paths:

```bash
python examples/main.py plot_results \
  --results-root results/examples \
  --summary results/examples/summary.json \
  --output-dir results/examples/plots
```

This writes:
- combined summary:
  - `results/examples/summary.json`
- figures:
  - `results/examples/plots/`

## What to run now

### SUPPORT

Regenerate the SUPPORT baseline file and placeholder direct-weight file:

```bash
python data/support_preprocess.py
```

Run KASurv on SUPPORT:

```bash
python examples/main.py full_eval \
  --datasets SUPPORT \
  --provider openai \
  --model gpt-5.4 \
  --neo4j-password KasurvNeo4j2026! \
  --force-stage1 \
  --force-stage2 \
  --force-tuning \
  --force-replications
```

Run benchmark models on the same persisted splits:

```bash
python examples/benchmark.py \
  --full-eval \
  --datasets SUPPORT \
  --models llm_ac,llm_rsf,coxph,ac,rsf \
  --force-tuning \
  --force-replications
```

Important:
- `data/SUPPORT/direct_weights_from_llm.json` now contains an explicit GPT-derived direct prior
- `data/RHC/direct_weights_from_llm.json` now contains an explicit GPT-derived direct prior

### RHC

Regenerate the RHC baseline file from `SurvSet`:

```bash
python data/rhc_preprocess.py
```

Run KASurv on RHC:

```bash
python examples/main.py full_eval \
  --datasets RHC \
  --provider openai \
  --model gpt-5.4 \
  --neo4j-password KasurvNeo4j2026! \
  --force-stage1 \
  --force-stage2 \
  --force-tuning \
  --force-replications
```

Run benchmark models on the same persisted splits:

```bash
python examples/benchmark.py \
  --full-eval \
  --datasets RHC \
  --models llm_ac,llm_rsf,coxph,ac,rsf \
  --force-tuning \
  --force-replications
```

### KASurv: rerun NKI70 with the improved query pipeline

Use this when you want fresh Stage 1 retrieval and fresh Stage 2 canonicalization for NKI70:

```bash
python examples/main.py full_eval \
  --datasets NKI70 \
  --provider openai \
  --model gpt-5.4 \
  --neo4j-password KasurvNeo4j2026! \
  --force-stage1 \
  --force-stage2 \
  --force-tuning \
  --force-replications
```

### KASurv: rerun METABRIC on the reduced feature set

The default METABRIC path now points to:
- `data/METABRIC/metabric_baseline_imputed_reduced.csv`

Use:

```bash
python examples/main.py full_eval \
  --datasets METABRIC \
  --provider openai \
  --model gpt-5.4 \
  --neo4j-password KasurvNeo4j2026! \
  --force-stage1 \
  --force-stage2 \
  --force-tuning \
  --force-replications
```

### Benchmark: rerun METABRIC and NKI70 on the matching shared splits

This uses:
- the same shared outer train/test splits as `examples/main.py`
- reduced METABRIC direct weights from:
  - `data/METABRIC/direct_weights_from_llm_reduced.json`

```bash
python examples/benchmark.py \
  --full-eval \
  --datasets METABRIC,NKI70 \
  --models llm_ac,llm_rsf,coxph,ac,rsf \
  --force-tuning \
  --force-replications
```

### Rebuild plots after reruns

```bash
python examples/main.py plot_results
```

## Main output files

Per dataset:
- `results/examples/eval/<dataset>/stage1.json`
- `results/examples/eval/<dataset>/stage2_<provider>.json`
- `results/examples/eval/<dataset>/kg_manifest.json`
- `results/examples/eval/<dataset>/score_info.json`
- `results/examples/eval/<dataset>/model_results.json`
- `results/examples/eval/<dataset>/dataset_summary.json`
- `results/examples/eval/<dataset>/tuning/...`
- `results/examples/eval/<dataset>/replications/...`

Combined across existing eval + benchmark folders:
- `results/examples/summary.json`

## Models currently evaluated

Baselines:
- `adaptive_lasso_cox`
- `random_survival_forest`

Knowledge-augmented:
- `ka_adaptive_lasso_cox`
- `ka_adaptive_group_lasso_cox`
- `ka_random_survival_forest`

`ka_group_random_survival_forest` is not part of the active evaluation path.

## Plot interpretation

The current plotting code combines:
- KASurv results from `results/examples/eval/<dataset>/dataset_summary.json`
- benchmark results from `results/examples/benchmark/<dataset>/dataset_summary.json`

It plots:
- one lasso-family figure per dataset
- one forest-family figure per dataset
- all available benchmark baselines and KASurv methods on the same figure
- per-model C-index / IBS curves only when the mean/std values are present

## Benchmark script

There is also a separate baseline-only benchmark runner:

- [examples/benchmark.py](/Users/taehyo/Local_Document/github_repos/KASurv/examples/benchmark.py)

Example:

```bash
python examples/benchmark.py \
  --dataset ADNI \
  --models llm_ac,llm_rsf,ac,rsf \
  --test-size 0.5 \
  --seed 42
```

Full benchmark evaluation:

```bash
python examples/benchmark.py \
  --full-eval \
  --datasets ADNI,METABRIC,NKI70,SUPPORT \
  --models llm_ac,llm_rsf,coxph,ac,rsf
```

## Notes

- `Stage 2` does not use free-form entity generation. It resolves to fixed canonical IDs from `data/<dataset>/dataset_config.json`.
- `Stage 1` now uses feature names, aliases, and definitions when constructing retrieval queries.
- The group-RSF variant has been removed from the active repo workflow.
- Outer train/test splits are persisted under `results/examples/shared_splits/` and reused by both KASurv and benchmark full-eval runs.
