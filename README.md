# KASurv

Knowledge-augmented survival modeling for structured data.

## Current pipeline

The current implementation has four stages.

1. Stage 1 retrieves external evidence from PubTator3, with PubMed fallback when PubTator3 does not return a useful entity or relation signal.
2. Stage 2 uses an LLM to validate PubTator3 mappings or canonicalize PubMed fallback evidence into deterministic relation records.
3. Stage 3 builds a Neo4j knowledge graph and computes deterministic feature-level or group-level scores.
4. Stage 4 fits survival learners using the Stage 3 scores.

Only Stage 2 uses an LLM. Stages 1, 3, and 4 are deterministic once the evidence records are fixed.

## Install

From the repository root:

```bash
cd /Users/taehyo/Local_Document/github_repos/KASurv
pip install -e .
```

## Required setup

### API keys

OpenAI:

```bash
export OPENAI_API_KEY='your_key_here'
```

Anthropic:

```bash
export ANTHROPIC_API_KEY='your_key_here'
```

### Neo4j

Neo4j must be running locally.

```bash
export NEO4J_URI='bolt://localhost:7687'
export NEO4J_USERNAME='neo4j'
export NEO4J_PASSWORD='KasurvNeo4j2026!'
export NEO4J_DATABASE='neo4j'
```

You can test the local database with:

```bash
cypher-shell -u neo4j -p KasurvNeo4j2026!
```

Then exit with:

```cypher
:exit
```

## What ADNI subset is used right now

The current real-data test run uses the following ADNI subset from `data/ADNI/adni_baseline_imputed.csv`:

- all original non-SNP ADNIMERGE variables, excluding `PTID`, `duration`, and `event`
- plus the first `50` SNP variables in the processed file

Current counts:

- `32` original ADNI variables
- `67` ADSP exact-locus SNP variables
- `99` total model features

## What to run

### Step 1: build the knowledge graph

This runs Stage 1, Stage 2, and Stage 3, writes Stage 1/2 JSON files, stores the graph in Neo4j, and exports visualizable graph artifacts.

OpenAI example:

```bash
python examples/main.py build_kg --provider openai --model gpt-5.4 --neo4j-password KasurvNeo4j2026!
```

Anthropic example:

```bash
python examples/main.py build_kg --provider anthropic --model claude-sonnet-4-5 --neo4j-password KasurvNeo4j2026!
```

This creates a run directory under:

- `results/examples/`

For example:

- `results/examples/adni_build_20260430_123456/`

Inside that run directory you will get:

- `stage1.json`
- `stage2_<provider>.json`
- `kg_manifest.json`
- `graph/kg_graph.json`
- `graph/kg_graph.graphml`
- `graph/kg_queries.cypher`

`stage2_<provider>.json` stores the structured canonical claims and evidence records. The actual KG is stored in Neo4j and also exported to the files under `graph/`.

The command will print the manifest path.

### Step 2: run the survival models from the saved manifest

Use the manifest printed by Step 1:

```bash
python examples/main.py run_models --manifest results/examples/adni_build_20260430_123456/kg_manifest.json --neo4j-password KasurvNeo4j2026!
```

This does not rebuild Stage 1 or Stage 2. It reconnects to Neo4j, computes Stage 3 scores, loads the ADNI subset, and fits Stage 4 models.

By default it fits:

- `ka_adaptive_lasso_cox`
- `ka_adaptive_group_lasso_cox`
- `ka_random_survival_forest`
- `ka_group_random_survival_forest`

It writes back into the same run directory:

- `score_info.json`
- `model_results.json`

### Optional: run only selected survival models

```bash
python examples/main.py run_models --manifest results/examples/adni_build_20260430_123456/kg_manifest.json --neo4j-password KasurvNeo4j2026! --models ka_adaptive_lasso_cox,ka_random_survival_forest
```

## Benchmark baselines

A separate benchmark example is available at:

- [examples/benchmark.py](/Users/taehyo/Local_Document/github_repos/KASurv/examples/benchmark.py)

It benchmarks these four baselines:

- `llm_ac`
- `llm_rsf`
- `ac`
- `rsf`

Supported benchmark datasets:

- `ADNI`
- `METABRIC`
- `NKI70`

### Local benchmark examples

All four benchmark models on ADNI:

```bash
python examples/benchmark.py --dataset ADNI --models llm_ac,llm_rsf,ac,rsf --test-size 0.5 --seed 42
```

All four benchmark models on METABRIC:

```bash
python examples/benchmark.py --dataset METABRIC --models llm_ac,llm_rsf,ac,rsf --test-size 0.5 --seed 42
```

All four benchmark models on NKI70:

```bash
python examples/benchmark.py --dataset NKI70 --models llm_ac,llm_rsf,ac,rsf --test-size 0.5 --seed 42
```

ADNI, data-driven baselines only:

```bash
python examples/benchmark.py --dataset ADNI --models ac,rsf --test-size 0.5 --seed 42
```

METABRIC, data-driven baselines only:

```bash
python examples/benchmark.py --dataset METABRIC --models ac,rsf --test-size 0.5 --seed 42
```

NKI70, data-driven baselines only:

```bash
python examples/benchmark.py --dataset NKI70 --models ac,rsf --test-size 0.5 --seed 42
```

ADNI, LLM-guided baselines:

```bash
python examples/benchmark.py --dataset ADNI --models llm_ac,llm_rsf --test-size 0.5 --seed 42
```

The benchmark writes results to the fixed directory:

- `results/examples/benchmark/benchmark_results.json`

The saved JSON includes:

- test-set `c_index`
- test-set `integrated_brier_score`
- ranked `feature_importance` for each fitted model

### HPC benchmark submission

The Slurm benchmark pipeline does two stages:

1. `--tune-only` jobs tune Cox-family lambda values by test size using CV on the training split
2. benchmark array jobs run the requested number of repetitions using the tuned lambdas

Submit ADNI:

```bash
DATASET=ADNI bash slurm/submit_benchmarks.sh
```

Submit ADNI with all four models explicitly:

```bash
DATASET=ADNI MODELS=llm_ac,llm_rsf,ac,rsf bash slurm/submit_benchmarks.sh
```

Submit METABRIC with all four models explicitly:

```bash
DATASET=METABRIC MODELS=llm_ac,llm_rsf,ac,rsf bash slurm/submit_benchmarks.sh
```

Submit NKI70 with all four models explicitly:

```bash
DATASET=NKI70 MODELS=llm_ac,llm_rsf,ac,rsf bash slurm/submit_benchmarks.sh
```

Submit METABRIC:

```bash
DATASET=METABRIC bash slurm/submit_benchmarks.sh
```

Submit NKI70:

```bash
DATASET=NKI70 bash slurm/submit_benchmarks.sh
```

Submit data-driven baselines only:

```bash
DATASET=ADNI MODELS=ac,rsf bash slurm/submit_benchmarks.sh
```

Submit LLM-guided baselines with a custom weight file:

```bash
DATASET=ADNI MODELS=llm_ac,llm_rsf bash slurm/submit_benchmarks.sh
```

## Package API

Minimal programmatic use:

```python
from kasurv import build

kg = build(
    dataset="ADNI",
    provider="openai",
    model="gpt-5.4",
    neo4j_password="KasurvNeo4j2026!",
)

cox_w, rsf_w = kg.score(group=False)
cox_wg, rsf_wg = kg.score(group=True)
print(kg.last_score_info)
```

## What `kg.score(...)` returns

### `kg.score(group=False)`

Returns:

- `cox_w`: feature-level Cox penalty weights, computed as `1 - s(feature)`
- `rsf_w`: feature-level RSF proposal scores, computed as `s(feature)`

### `kg.score(group=True)`

Attempts grouped scoring with spectral clustering on the retained feature set.

If stable group structure exists, it returns:

- `cox_wg`: group-level Cox penalty weights, computed as `1 - s(group)`
- `rsf_wg`: group-level RSF proposal scores, computed as `s(group)`

If group structure is weak or unstable, it automatically falls back to the feature-level result.

Extra details are stored in:

```python
kg.last_score_info
```
