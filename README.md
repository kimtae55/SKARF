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
- `50` SNP variables
- `82` total model features

## What to run

### Step 1: build the knowledge graph

This runs Stage 1, Stage 2, and Stage 3, writes Stage 1/2 JSON files, and stores the graph in Neo4j.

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

The command will print the manifest path.

### Step 2: run the survival models from the saved manifest

Use the manifest printed by Step 1:

```bash
python examples/main.py run_models --manifest results/examples/adni_build_20260430_123456/kg_manifest.json --neo4j-password KasurvNeo4j2026!
```

This does not rebuild Stage 1 or Stage 2. It reconnects to Neo4j, computes Stage 3 scores, loads the ADNI subset, and fits Stage 4 models.

By default it fits:

- adaptive lasso Cox
- adaptive group-aware Cox
- random survival forest
- slanted random survival forest

It writes back into the same run directory:

- `score_info.json`
- `model_results.json`

### Optional: run only selected survival models

```bash
python examples/main.py run_models --manifest results/examples/adni_build_20260430_123456/kg_manifest.json --neo4j-password KasurvNeo4j2026! --models adaptive_lasso_cox,slanted_random_survival_forest
```

## Benchmark baselines

A separate benchmark example is available at:

- [examples/benchmark.py](/Users/taehyo/Local_Document/github_repos/KASurv/examples/benchmark.py)

It benchmarks these four baselines on ADNI:

- `llm_lasso`
- `enriched_survival_forest`
- `adaptive_lasso`
- `survival_random_forest`

### Run all benchmark models

```bash
python examples/benchmark.py --weights-json path/to/weights.json
```

### Run selected benchmark models

```bash
python examples/benchmark.py --models llm_lasso,enriched_survival_forest --weights-json path/to/weights.json
```

The benchmark writes results to:

- `results/examples/benchmark_<timestamp>/benchmark_results.json`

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
