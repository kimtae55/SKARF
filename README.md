# SKARF

SKARF is a knowledge-graph-enriched random survival forest for right-censored biomedical prediction. It retrieves endpoint-specific PubMed evidence for dataset variables, verifies feature--endpoint claims with a constrained LLM schema, builds a provenance-preserving biomedical knowledge graph, and injects the resulting literature prior into survival-forest feature proposal probabilities.

## Installation

```bash
git clone <repo-url>
cd KASurv
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Required services and credentials:

```bash
export OPENAI_API_KEY="<openai-api-key>"        # or ANTHROPIC_API_KEY
export NEO4J_URI="bolt://localhost:7687"
export NEO4J_USERNAME="neo4j"
export NEO4J_PASSWORD="<neo4j-password>"
export NEO4J_DATABASE="neo4j"
```

## Pipeline

The pipeline has four stages:

1. `Stage 1`: retrieve endpoint-aware PubMed abstracts for each feature.
2. `Stage 2`: verify and canonicalize evidence with constrained LLM output.
3. `Stage 3`: build/export the Neo4j knowledge graph and KG feature scores.
4. `Stage 4`: fit SKARF or benchmark survival models.

Supported example datasets are `ADNI`, `METABRIC`, `TCGA`, `NKI70`, `SUPPORT`, and `RHC`.

## Stage Commands

### Stage 1: PubMed Evidence Retrieval

```bash
python -m kasurv.stage1 \
  --dataset TCGA \
  --fast-pubmed \
  --pubmed-batch-size 12 \
  --pubmed-batch-retmax 250 \
  --out results/examples/tcga/stage1.json
```

### Stage 2: LLM Evidence Verification

```bash
python -m kasurv.stage2 \
  --stage1 results/examples/tcga/stage1.json \
  --provider openai \
  --model gpt-5.4 \
  --out results/examples/tcga/stage2_openai.json
```

### Stage 3: Knowledge Graph Construction

```bash
python -m kasurv.stage3 \
  --stage2 results/examples/tcga/stage2_openai.json \
  --uri "$NEO4J_URI" \
  --username "$NEO4J_USERNAME" \
  --password "$NEO4J_PASSWORD" \
  --database "$NEO4J_DATABASE" \
  --replace-dataset \
  --export-dir results/examples/tcga/graph
```

### Stage 4: Model Fitting

`run_models` consumes the manifest written by `build_kg`, which runs Stages 1-3 and saves `kg_manifest.json`:

```bash
python examples/main.py build_kg \
  --dataset TCGA \
  --provider openai \
  --model gpt-5.4 \
  --neo4j-password "$NEO4J_PASSWORD" \
  --run-dir results/examples/eval/tcga \
  --fast-pubmed
```

```bash
python examples/main.py run_models \
  --manifest results/examples/eval/tcga/kg_manifest.json \
  --neo4j-password "$NEO4J_PASSWORD" \
  --models ka_random_survival_forest \
  --test-size 0.8 \
  --forest-trees 50
```

## End-to-End Evaluation

Build or reuse KG artifacts and run replicated SKARF evaluation:

```bash
python examples/main.py full_eval \
  --datasets ADNI,METABRIC,TCGA \
  --provider openai \
  --model gpt-5.4 \
  --neo4j-password "$NEO4J_PASSWORD" \
  --test-sizes 0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.85,0.9,0.95 \
  --n-reps 50
```

Run benchmark baselines:

```bash
python examples/benchmark.py \
  --full-eval \
  --datasets ADNI,METABRIC,TCGA \
  --provider openai \
  --model gpt-5.4 \
  --models rsf,enriched_rsf,llm_rank,llm_score,lmpriors \
  --test-sizes 0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.85,0.9,0.95 \
  --n-reps 50
```

Run the component ablation:

```bash
python examples/main.py ablation_eval \
  --datasets ADNI,METABRIC,TCGA \
  --provider openai \
  --model gpt-5.4 \
  --neo4j-password "$NEO4J_PASSWORD" \
  --test-sizes 0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.85,0.9,0.95 \
  --n-reps 50
```

Generate paper figures from existing results:

```bash
python examples/main.py plot_results
python examples/plot_mechanism_figures.py
```

Primary outputs are written under `results/examples/`, including `plots/benchmark.png`, `plots/ablation.png`, and KG audit figures.
