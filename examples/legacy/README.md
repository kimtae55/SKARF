# Historical graph-backed experiments

These scripts reproduce prior experiments and are not part of the public SKARF package. From the repository root, install optional historical dependencies with `pip install -e ".[legacy]"`.

## Legacy stage commands

The older graph-backed workflow has four stages. It is retained for reproducing earlier scripts; the public `build` + `SKARF` path above implements the manuscript's score formula, additive proposal weights, and cross-validated lambda:

1. `Stage 1`: retrieve endpoint-aware PubMed abstracts for each feature.
2. `Stage 2`: verify and canonicalize evidence with constrained LLM output.
3. `Stage 3`: build/export the Neo4j knowledge graph and KG feature scores.
4. `Stage 4`: fit legacy forest helpers or benchmark survival models.

Supported example datasets are `ADNI`, `METABRIC`, `TCGA`, `NKI70`, `SUPPORT`, and `RHC`.

## Stage Commands

### Stage 1: PubMed Evidence Retrieval

```bash
python -m skarf.pubmed \
  --dataset TCGA \
  --exclude-cohort-mentions \
  --published-until 2019-12-31 \
  --fast-pubmed \
  --pubmed-batch-size 12 \
  --pubmed-batch-retmax 250 \
  --out results/examples/tcga/stage1.json
```

### Stage 2: LLM Evidence Verification

```bash
python -m skarf.llm_verification \
  --stage1 results/examples/tcga/stage1.json \
  --provider openai \
  --model gpt-5.4 \
  --max-articles 10 \
  --out results/examples/tcga/stage2_openai.json
```

### Stage 3: Knowledge Graph Construction

```bash
python -m examples.legacy.knowledge_graph \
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
