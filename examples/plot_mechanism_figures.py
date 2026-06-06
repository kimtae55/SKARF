from __future__ import annotations

import json
import math
import os
import textwrap
from pathlib import Path

import numpy as np


DATASETS = ["ADNI", "METABRIC", "TCGA"]
DATASET_SLUG = {name: name.lower() for name in DATASETS}
PLOTS_DIR = Path(os.environ.get("KASURV_PLOTS_DIR", "results/examples/plots"))
KG_ROOT = Path(os.environ.get("KASURV_KG_ROOT", "results/examples/eval"))

INK = "#17212b"
MUTED = "#667085"
GRID = "#d8dee9"
PAPER = "#fbfaf7"
CARD = "#ffffff"
BLUE = "#2563eb"
GREEN = "#16a34a"
RED = "#dc2626"
ORANGE = "#f97316"
GRAY = "#9ca3af"
PURPLE = "#7c3aed"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def normalize(scores: dict[str, float], features: list[str] | None = None) -> dict[str, float]:
    names = list(features or scores.keys())
    vals = {name: max(float(scores.get(name, 0.0) or 0.0), 0.0) for name in names}
    vmax = max(vals.values(), default=0.0)
    if vmax <= 0.0:
        return {name: 0.0 for name in names}
    return {name: float(vals[name] / vmax) for name in names}


def shorten_feature(name: str, max_len: int = 26) -> str:
    aliases = {
        "paper_age_at_initial_pathologic_diagnosis": "age at diagnosis",
        "paper_pathologic_stage": "pathologic stage",
        "paper_BRCA_Pathology": "BRCA pathology",
        "paper_BRCA_Subtype_PAM50": "PAM50 subtype",
        "treatments_pharmaceutical_treatment_or_therapy": "pharma therapy",
        "treatments_radiation_treatment_or_therapy": "radiation therapy",
        "lymph_nodes_examined_positive": "positive lymph nodes",
        "nottingham_prognostic_index": "NPI",
        "pam50_+_claudin-low_subtype": "PAM50/claudin subtype",
        "age_at_diagnosis": "age at diagnosis",
        "neoplasm_histologic_grade": "histologic grade",
    }
    label = aliases.get(name, name)
    if label.startswith("ENSG"):
        label = label.split(".")[0].replace("ENSG00000", "ENSG")
    label = label.replace("_", " ")
    return label if len(label) <= max_len else label[: max_len - 1] + "…"


def setup_style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": PAPER,
            "axes.facecolor": CARD,
            "axes.edgecolor": "#e5e7eb",
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "savefig.facecolor": PAPER,
        }
    )


def feature_importance_map(dataset: str) -> dict[str, float]:
    slug = DATASET_SLUG[dataset]
    path = Path(f"results/examples/benchmark/{slug}/replications/p_1.00/test_size_0.1/rep_000.json")
    model = ((load_json(path).get("models") or {}).get("enriched_rsf") or {})
    importance = model.get("feature_importance") or []
    if isinstance(importance, dict):
        return {str(k): float(v) for k, v in importance.items()}
    return {str(item["feature"]): float(item.get("importance", 0.0)) for item in importance if isinstance(item, dict)}


def benchmark_feature_importance_map(dataset: str, model_name: str) -> dict[str, float]:
    slug = DATASET_SLUG[dataset]
    path = Path(f"results/examples/benchmark/{slug}/replications/p_1.00/test_size_0.1/rep_000.json")
    model = ((load_json(path).get("models") or {}).get(model_name) or {})
    importance = model.get("feature_importance") or []
    if isinstance(importance, dict):
        return {str(k): float(v) for k, v in importance.items()}
    return {str(item["feature"]): float(item.get("importance", 0.0)) for item in importance if isinstance(item, dict) and item.get("feature") is not None}


def ablation_model_scores(dataset: str, model: str) -> dict[str, float]:
    slug = DATASET_SLUG[dataset]
    path = Path(f"results/examples/ablation/{slug}/replications/p_1.00/test_size_0.1/rep_000.json")
    payload = ((load_json(path).get("models") or {}).get(model) or {})
    return {str(k): float(v) for k, v in dict(payload.get("feature_scores") or {}).items()}


def kg_scores(dataset: str) -> dict[str, float]:
    scores = ablation_model_scores(dataset, "literature_only_rsf")
    if scores:
        return scores
    slug = DATASET_SLUG[dataset]
    score_info = load_json(Path(f"results/examples/eval/{slug}/score_info.json"))
    return {str(k): float(v) for k, v in dict(score_info.get("feature_scores") or {}).items()}


def ka_scores(dataset: str) -> dict[str, float]:
    scores = ablation_model_scores(dataset, "kg_data_enriched_rsf")
    if scores:
        return scores
    slug = DATASET_SLUG[dataset]
    path = Path(f"results/examples/eval/{slug}/replications/p_1.00/test_size_0.1/rep_000.json")
    payload = ((load_json(path).get("models") or {}).get("ka_random_survival_forest") or {})
    return {str(k): float(v) for k, v in dict(payload.get("feature_scores") or {}).items()}


def stage2_features(dataset: str) -> dict:
    slug = DATASET_SLUG[dataset]
    for path in [
        KG_ROOT / slug / "stage2_openai.json",
        Path("results/examples/eval") / slug / "stage2_openai.json",
        Path("results/examples/ablation") / slug / "stage2_openai.json",
    ]:
        features = dict(load_json(path).get("features") or {})
        if features:
            return features
    return {}


def stage1_features(dataset: str) -> dict:
    slug = DATASET_SLUG[dataset]
    return dict(load_json(KG_ROOT / slug / "stage1.json").get("features") or {})


def has_pubmed_abstracts(feature_record: dict) -> bool:
    pubmed = feature_record.get("pubmed_abstracts") or feature_record.get("pubmed_fallback") or {}
    return bool(pubmed.get("pmids") or pubmed.get("articles"))


def pubmed_abstract_count(feature_record: dict) -> int:
    pubmed = feature_record.get("pubmed_abstracts") or feature_record.get("pubmed_fallback") or {}
    pmids = pubmed.get("pmids") or []
    if isinstance(pmids, list):
        return len(pmids)
    return 0


def feature_evidence_summary(dataset: str) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for feature, payload in stage2_features(dataset).items():
        aggregate = dict(payload.get("aggregate") or {})
        records = payload.get("paper_records") or dict(payload.get("llm_response") or {}).get("paper_records") or []
        kept = [record for record in records if bool(record.get("keep"))]
        support = int(aggregate.get("n_supporting_papers", 0) or sum(1 for record in kept if record.get("polarity") == "support"))
        contradict = int(aggregate.get("n_contradicting_papers", 0) or sum(1 for record in kept if record.get("polarity") == "contradict"))
        concept = dict(aggregate.get("canonical_feature_concept") or dict(payload.get("llm_response") or {}).get("canonical_feature_concept") or {})
        endpoint = dict(aggregate.get("canonical_outcome_concept") or dict(payload.get("llm_response") or {}).get("canonical_outcome_concept") or {})
        bridges = []
        for record in kept:
            for bridge in record.get("bridge_concepts") or []:
                bridge_name = str(dict(bridge).get("name") or "").strip()
                if bridge_name and bridge_name not in bridges:
                    bridges.append(bridge_name)
        out[str(feature)] = {
            "route": str(payload.get("route") or "unknown"),
            "support": support,
            "contradict": contradict,
            "kept": int(aggregate.get("n_kept_papers", 0) or len(kept)),
            "included": bool(aggregate.get("feature_included", support > 0)),
            "concept": str(concept.get("name") or feature),
            "endpoint": str(endpoint.get("name") or "survival endpoint"),
            "pmids": [str(record.get("pmid")) for record in kept if record.get("pmid")][:2],
            "title": str((kept[0] if kept else {}).get("title") or ""),
            "relation": str((kept[0] if kept else {}).get("relation_type") or "associated_with"),
            "bridges": bridges[:2],
        }
    return out


def collect_scores(dataset: str) -> tuple[list[str], dict[str, float], dict[str, float], dict[str, float]]:
    kg = kg_scores(dataset)
    data = feature_importance_map(dataset)
    ka = ka_scores(dataset)
    features = sorted(set(kg) | set(data) | set(ka))
    return features, normalize(kg, features), normalize(data, features), normalize(ka, features)


def spearman_like(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return 0.0
    try:
        from scipy.stats import rankdata
    except ImportError:  # pragma: no cover
        rankdata = None

    if rankdata is not None:
        xr = np.asarray(rankdata(x, method="average"), dtype=float)
        yr = np.asarray(rankdata(y, method="average"), dtype=float)
    else:
        xr = np.argsort(np.argsort(x)).astype(float)
        yr = np.argsort(np.argsort(y)).astype(float)
    xr -= float(np.mean(xr))
    yr -= float(np.mean(yr))
    denom = float(np.linalg.norm(xr) * np.linalg.norm(yr))
    return 0.0 if denom <= 0 else float(np.dot(xr, yr) / denom)


def add_panel_label(ax, label: str) -> None:
    ax.text(
        0.02,
        0.96,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=16,
        fontweight="bold",
        color=INK,
    )


def plot_feature_weight_case_study() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    setup_style()
    benchmark_methods = [
        ("SKARF", "ka", RED),
        ("RSF", "rsf", "#8c564b"),
        ("Enriched RSF", "enriched_rsf", GREEN),
        ("LLM-Rank", "llm_rank", ORANGE),
        ("LLM-Score", "llm_score", PURPLE),
        ("LMPriors", "lmpriors", GRAY),
    ]
    cmap = LinearSegmentedColormap.from_list("importance_red", ["#fff7ed", "#fecaca", RED])
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(14.8, 5.8), constrained_layout=True)
    image = None

    for ax, dataset in zip(axes.ravel(), DATASETS, strict=False):
        ka_raw = ka_scores(dataset)
        available = {"ka": normalize(ka_raw)}
        for _, key, _ in benchmark_methods[1:]:
            values = benchmark_feature_importance_map(dataset, key)
            if values:
                available[key] = normalize(values)

        top_features = sorted(ka_raw, key=lambda name: float(ka_raw.get(name, 0.0)), reverse=True)[:9]
        if not top_features:
            top_features = sorted(set().union(*[set(v) for v in available.values()]))[:9]
        rows = list(reversed(top_features))
        columns = [(label, key, color) for label, key, color in benchmark_methods if key in available]
        matrix = np.asarray([[available[key].get(feature, 0.0) for _, key, _ in columns] for feature in rows], dtype=float)

        image = ax.imshow(matrix, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto", zorder=1)
        ax.set_title(dataset, fontsize=15, fontweight="bold", color=INK, pad=10)
        ax.set_yticks(np.arange(len(rows)), [shorten_feature(name, 27) for name in rows], fontsize=9.0)
        ax.set_xticks(np.arange(len(columns)), [label for label, _, _ in columns], fontsize=8.6, rotation=35, ha="right")
        ax.tick_params(axis="both", length=0)
        ax.set_xticks(np.arange(-0.5, len(columns), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.7)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.spines[:].set_visible(False)

        # Use dots to make the SKARF ranking explicit and avoid reading the plot as only a heatmap.
        for y, feature in enumerate(rows):
            for x, (_, key, color) in enumerate(columns):
                val = available[key].get(feature, 0.0)
                if val >= 0.60:
                    text_color = "white" if val > 0.78 else INK
                    ax.text(x, y, f"{val:.2f}", ha="center", va="center", fontsize=7.0, color=text_color, fontweight="bold" if key == "ka" else "normal")
        ax.text(
            0.0,
            1.035,
            "rows sorted by SKARF importance",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.4,
            color=MUTED,
        )

    if image is not None:
        cbar = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.80, pad=0.015)
        cbar.set_label("Normalized feature importance", fontsize=10, color=MUTED)
    fig.suptitle(
        "Top SKARF Feature Importances Compared with Benchmark Model Importances",
        fontsize=18,
        fontweight="bold",
        color=INK,
    )
    fig.savefig(PLOTS_DIR / "feature_weight_case_study.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

def plot_kg_evidence_coverage() -> None:
    import matplotlib.pyplot as plt

    setup_style()
    rows = []
    for dataset in DATASETS:
        summaries = feature_evidence_summary(dataset)
        if summaries:
            pm = no = 0
            supports = []
            for info in summaries.values():
                support = int(info["support"])
                supports.append(support)
                if support > 0:
                    pm += 1
                else:
                    no += 1
            total = max(len(summaries), 1)
        else:
            stage1 = stage1_features(dataset)
            pm = sum(1 for record in stage1.values() if has_pubmed_abstracts(dict(record or {})))
            no = max(len(stage1) - pm, 0)
            supports = [pubmed_abstract_count(dict(record or {})) for record in stage1.values()]
            total = max(len(stage1), 1)
        rows.append(
            {
                "dataset": dataset,
                "pm": pm,
                "no": no,
                "total": total,
                "mean": float(np.mean(supports)) if supports else 0.0,
                "supported": pm,
            }
        )

    fig = plt.figure(figsize=(12.0, 5.8), constrained_layout=True)
    gs = fig.add_gridspec(1, len(DATASETS) + 1, width_ratios=[*[1 for _ in DATASETS], 0.08])
    colors = [ORANGE, "#d1d5db"]
    for idx, row in enumerate(rows):
        ax = fig.add_subplot(gs[0, idx])
        values = [row["pm"], row["no"]]
        wedges, _ = ax.pie(values, colors=colors, startangle=90, counterclock=False, wedgeprops={"width": 0.36, "edgecolor": PAPER, "linewidth": 2})
        supported_pct = 100 * row["supported"] / row["total"]
        ax.text(0, 0.05, f"{supported_pct:.0f}%", ha="center", va="center", fontsize=24, fontweight="bold", color=INK)
        ax.text(0, -0.18, "supported", ha="center", va="center", fontsize=9, color=MUTED)
        ax.set_title(row["dataset"], fontsize=14, fontweight="bold", color=INK)
        ax.text(0, -1.27, f"mean claims/feature: {row['mean']:.1f}", ha="center", fontsize=9, color=MUTED)
    legend_ax = fig.add_subplot(gs[0, len(DATASETS)])
    legend_ax.axis("off")
    fig.legend(
        wedges,
        ["PubMed abstract support", "No retained support"],
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=11,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.suptitle("Auditable Literature Coverage Across Datasets", fontsize=17, fontweight="bold", color=INK)
    fig.savefig(PLOTS_DIR / "kg_evidence_coverage.png", dpi=220, bbox_inches="tight")
    plt.close(fig)



def plot_kg_coverage_diagnostics() -> None:
    import matplotlib.pyplot as plt

    setup_style()
    diagnostics = []
    for dataset in DATASETS:
        summaries = feature_evidence_summary(dataset)
        stage1 = stage1_features(dataset)
        has_stage2 = bool(summaries)
        feature_keys = list(summaries) if has_stage2 else list(stage1)
        total = max(len(feature_keys), 1)
        if has_stage2:
            canonicalized = sum(1 for feature, info in summaries.items() if str(info.get("concept") or feature).strip())
            support = 0
            raw_scores = []
            for info in summaries.values():
                n_support = int(info.get("support") or 0)
                n_contradict = int(info.get("contradict") or 0)
                if n_support > 0:
                    support += 1
                raw_scores.append(max(float(np.log1p(n_support) * (1.0 - (n_contradict / (n_support + n_contradict + 1.0)))), 0.0))
            score_values = np.asarray(raw_scores, dtype=float)
            score_label = r"Normalized $s_j^{\mathrm{kg}}$"
        else:
            canonicalized = sum(1 for record in stage1.values() if str(((record.get("feature") or {}).get("selected") or {}).get("name") or "").strip())
            support = None
            score_values = np.asarray([np.log1p(pubmed_abstract_count(dict(stage1.get(feature) or {}))) for feature in feature_keys], dtype=float)
            score_label = "Normalized PubMed PMID count"
        pubmed = sum(1 for feature in feature_keys if has_pubmed_abstracts(dict(stage1.get(feature) or {})))
        if score_values.size and float(np.max(score_values)) > 0.0:
            score_values = score_values / float(np.max(score_values))
        counts = {
            "Canonicalized": canonicalized,
            "PubMed abstracts": pubmed,
        }
        if support is not None:
            counts["Retained support"] = support
        diagnostics.append(
            {
                "dataset": dataset,
                "total": total,
                "counts": counts,
                "scores": score_values,
                "score_label": score_label,
            }
        )

    fig = plt.figure(figsize=(12.2, 8.2), constrained_layout=True)
    gs = fig.add_gridspec(2, len(DATASETS), height_ratios=[1.18, 0.92])
    bar_colors = {"Canonicalized": BLUE, "PubMed abstracts": ORANGE, "Retained support": RED}
    for col, row in enumerate(diagnostics):
        ax = fig.add_subplot(gs[0, col])
        metric_order = [metric for metric in bar_colors if metric in row["counts"]]
        values = [100.0 * row["counts"][metric] / row["total"] for metric in metric_order]
        y = np.arange(len(metric_order), dtype=float)
        ax.barh(y, values, color=[bar_colors[metric] for metric in metric_order], alpha=0.88)
        for yi, value in zip(y, values, strict=False):
            ax.text(min(value + 2.0, 103.0), yi, f"{value:.0f}%", va="center", ha="left", fontsize=7.8, color=MUTED)
        ax.set_yticks(y, metric_order if col == 0 else ["" for _ in metric_order], fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlim(0, 108)
        ax.set_title(str(row["dataset"]), fontsize=14, fontweight="bold", color=INK)
        ax.grid(axis="x", alpha=0.25, color=GRID)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("% of features", fontsize=9.0, color=MUTED)

        hist_ax = fig.add_subplot(gs[1, col])
        score_values = row["scores"]
        bins = np.linspace(0.0, 1.0, 11)
        hist_ax.hist(score_values, bins=bins, color="#fb7185", edgecolor="white", linewidth=1.0, alpha=0.92)
        if score_values.size:
            hist_ax.axvline(float(np.mean(score_values)), color=INK, lw=1.4, ls="--")
            hist_ax.text(float(np.mean(score_values)) + 0.02, hist_ax.get_ylim()[1] * 0.86, "mean", fontsize=7.4, color=INK)
        hist_ax.set_xlim(0.0, 1.0)
        hist_ax.set_xlabel(str(row.get("score_label") or r"Normalized $s_j^{\mathrm{kg}}$"), fontsize=9.0, color=MUTED)
        if col == 0:
            hist_ax.set_ylabel("Feature count", fontsize=9.0, color=MUTED)
        hist_ax.grid(axis="y", alpha=0.22, color=GRID)
        hist_ax.spines[["top", "right"]].set_visible(False)

    title = (
        "KG Coverage Diagnostics: PubMed Abstract Retrieval and Retrieval-Depth Distribution"
        if all(str(row.get("score_label")) == "Normalized PubMed PMID count" for row in diagnostics)
        else "KG Coverage Diagnostics: PubMed Abstract Retrieval, Retained Support, and KG-Score Distribution"
    )
    fig.suptitle(
        title,
        fontsize=17,
        fontweight="bold",
        color=INK,
    )
    fig.savefig(PLOTS_DIR / "kg_coverage_diagnostics.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

def plot_representative_kg_subgraphs() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch, Circle

    def wrap_label(text: str, width: int = 15) -> str:
        return textwrap.fill(str(text), width=width, break_long_words=False, break_on_hyphens=False)

    def display_feature_label(dataset: str, feature: str, concept: str) -> str:
        labels = {
            ("ADNI", "PTAU_bl"): "CSF p-tau",
            ("ADNI", "APOE4"): "APOE4 variable",
            ("METABRIC", "pr_status"): "PR status variable",
            ("METABRIC", "tumor_size"): "tumor size variable",
            ("TCGA", "paper_BRCA_Pathology"): "pathology variable",
            ("TCGA", "ENSG00000147257.15"): "ENSG00000\n147257.15",
        }
        return labels.get((dataset, feature), concept.replace("_", " "))

    def display_concept_label(dataset: str, feature: str, concept: str) -> str:
        labels = {
            ("ADNI", "PTAU_bl"): "phosphorylated tau",
            ("ADNI", "APOE4"): "APOE4 carrier status",
            ("METABRIC", "pr_status"): "progesterone receptor status",
            ("METABRIC", "tumor_size"): "tumor size",
            ("TCGA", "paper_BRCA_Pathology"): "breast cancer pathology",
            ("TCGA", "ENSG00000147257.15"): "G6PD expression",
        }
        return labels.get((dataset, feature), concept)

    def display_feature_relation(dataset: str, feature: str, relation: str) -> str:
        labels = {
            ("ADNI", "APOE4"): "measures",
        }
        return labels.get((dataset, feature), relation)

    def display_outcome_label(dataset: str, endpoint: str) -> str:
        labels = {
            "ADNI": "Alzheimer's disease",
            "METABRIC": "primary breast tumor",
            "TCGA": "breast invasive carcinoma",
        }
        return labels.get(dataset, endpoint)

    def display_bridge_label(dataset: str, bridge: str) -> str:
        labels = {
            ("METABRIC", "tamoxifen treatment efficacy"): "tamoxifen efficacy",
            ("METABRIC", "triple-negative breast cancer"): "triple-negative breast cancer",
            ("TCGA", "immunohistochemical and PAM50 subtypes"): "IHC and PAM50 subtypes",
        }
        return labels.get((dataset, bridge), bridge)

    def draw_node(ax, xy: tuple[float, float], radius: float, label: str, fc: str, ec: str, fontsize: float = 6.8, lw: float = 1.45) -> None:
        ax.add_patch(Circle(xy, radius=radius, facecolor=fc, edgecolor=ec, lw=lw, zorder=5))
        ax.text(xy[0], xy[1], wrap_label(label, 12), ha="center", va="center", fontsize=fontsize, color=INK, zorder=6)

    def relation_label(relation: str, weight: float) -> str:
        return f"{wrap_label(relation.replace('_', ' '), 14)}\nw={weight:.3f}"

    def weighted_path_label(relation: str, weight: float) -> str:
        return f"{wrap_label(relation.replace('_', ' '), 14)}\nw={weight:.3f}"

    def mapping_edge_label(relation: str, weight: float) -> str:
        return f"{wrap_label(relation.replace('_', ' '), 14)}\nw={weight:.3f}"

    def displayed_path_contributions(feature_score: float, path_pmids: list[list[str]]) -> list[float]:
        counts = [len(set(pmids)) for pmids in path_pmids]
        total = sum(counts)
        if total <= 0:
            return [0.0 for _ in path_pmids]
        return [float(feature_score * count / total) for count in counts]

    def draw_edge(
        ax,
        start: tuple[float, float],
        end: tuple[float, float],
        label: str,
        color: str,
        rad: float = 0.0,
        label_shift: tuple[float, float] = (0.0, 0.0),
        weight: float = 0.5,
        label_xy: tuple[float, float] | None = None,
        label_rotation: float = 0.0,
    ) -> None:
        visual_weight = math.sqrt(max(min(weight, 1.0), 0.0))
        lw = 1.00 + 2.15 * visual_weight
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
            mutation_scale=9,
                lw=lw,
                color=color,
                alpha=0.88,
                connectionstyle=f"arc3,rad={rad}",
            shrinkA=10,
            shrinkB=11,
                zorder=2,
            )
        )
        if label_xy is None:
            mx = (start[0] + end[0]) / 2 + label_shift[0]
            my = (start[1] + end[1]) / 2 + label_shift[1]
        else:
            mx, my = label_xy
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=4.7,
            color=INK,
            rotation=label_rotation,
            rotation_mode="anchor",
            bbox={"boxstyle": "round,pad=0.12,rounding_size=0.05", "fc": "#fffffff4", "ec": "#dbe3ef", "lw": 0.50},
            zorder=7,
        )

    def edge_label_pose(
        start: tuple[float, float],
        end: tuple[float, float],
        *,
        t: float = 0.5,
        offset: float = 0.0,
    ) -> tuple[tuple[float, float], float]:
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = math.hypot(dx, dy) or 1.0
        nx = -dy / length
        ny = dx / length
        xy = (start[0] + t * dx + offset * nx, start[1] + t * dy + offset * ny)
        angle = math.degrees(math.atan2(dy, dx))
        if angle > 90:
            angle -= 180
        elif angle < -90:
            angle += 180
        return xy, angle

    def rich_feature_records(dataset: str) -> list[dict[str, object]]:
        rows = []
        scores = normalize(kg_scores(dataset))
        for feature, payload in stage2_features(dataset).items():
            aggregate = dict(payload.get("aggregate") or {})
            endpoint = dict(aggregate.get("canonical_outcome_concept") or dict(payload.get("llm_response") or {}).get("canonical_outcome_concept") or {})
            concept = dict(aggregate.get("canonical_feature_concept") or dict(payload.get("llm_response") or {}).get("canonical_feature_concept") or {})
            records = payload.get("paper_records") or dict(payload.get("llm_response") or {}).get("paper_records") or []
            kept = [record for record in records if bool(record.get("keep"))]
            bridge_map: dict[str, dict[str, object]] = {}
            direct_pmids: dict[str, list[str]] = {}
            feature_relations = []
            for record in kept:
                pmid = str(record.get("pmid") or "").strip()
                f_rel = str(record.get("feature_to_concept_relation") or "measures")
                if f_rel not in feature_relations:
                    feature_relations.append(f_rel)
                bridges = record.get("bridge_concepts") or []
                if bridges:
                    for bridge in bridges:
                        bridge = dict(bridge)
                        name = str(bridge.get("name") or "").strip()
                        if not name:
                            continue
                        entry = bridge_map.setdefault(
                            name,
                            {
                                "name": name,
                                "feature_relation": str(bridge.get("feature_to_bridge_relation") or record.get("relation_type") or "associated_with"),
                                "outcome_relation": str(bridge.get("bridge_to_outcome_relation") or "associated_with"),
                                "pmids": [],
                            },
                        )
                        if pmid and pmid not in entry["pmids"]:
                            entry["pmids"].append(pmid)
                else:
                    rel = str(record.get("relation_type") or "associated_with")
                    direct_pmids.setdefault(rel, [])
                    if pmid and pmid not in direct_pmids[rel]:
                        direct_pmids[rel].append(pmid)
            feature_pmids = sorted({str(record.get("pmid")) for record in kept if record.get("pmid")})
            support = len(feature_pmids)
            rows.append(
                {
                    "feature": str(feature),
                    "concept": str(concept.get("name") or feature),
                    "endpoint": str(endpoint.get("name") or "survival endpoint"),
                    "feature_relation": feature_relations[0] if feature_relations else "measures",
                    "bridges": sorted(bridge_map.values(), key=lambda item: len(item["pmids"]), reverse=True),
                    "direct": sorted(direct_pmids.items(), key=lambda item: len(item[1]), reverse=True),
                    "support": support,
                    "feature_pmids": feature_pmids,
                    "score": float(scores.get(str(feature), 0.0)),
                }
            )
        return sorted(rows, key=lambda item: (len(item["bridges"]), item["support"], item["score"]), reverse=True)

    setup_style()
    fig, axes = plt.subplots(len(DATASETS), 1, figsize=(3.55, 6.85), constrained_layout=False)
    fig.subplots_adjust(left=0.025, right=0.985, top=0.985, bottom=0.075, hspace=0.19)
    fig.patch.set_facecolor("white")
    feature_style = ("#dff3ff", "#0ea5e9")
    concept_style = ("#dcfce7", "#16a34a")
    outcome_style = ("#fef3c7", "#f59e0b")

    preferred_features = {
        "ADNI": "APOE4",
        "METABRIC": "pr_status",
        "TCGA": "paper_BRCA_Pathology",
    }

    for ax, dataset in zip(np.ravel(axes), DATASETS, strict=False):
        rows = rich_feature_records(dataset)
        preferred = preferred_features.get(dataset)
        selected_row = next((row for row in rows if row.get("feature") == preferred), None)
        selected = [selected_row or rows[0]] if rows else []
        endpoint_text = display_outcome_label(dataset, str((selected[0] if selected else {}).get("endpoint") or "survival endpoint"))

        ax.set_axis_off()
        ax.set_facecolor("white")
        ax.set_xlim(-0.035, 1.02)
        ax.set_ylim(0, 1)
        ax.set_aspect("auto")
        ax.text(0.50, 0.985, dataset, fontsize=12.2, fontweight="bold", color=INK, ha="center", va="top")

        outcome_xy = (0.89, 0.50)
        draw_node(ax, outcome_xy, 0.067, endpoint_text, *outcome_style, fontsize=4.95, lw=1.55)

        for lane_idx, row in enumerate(selected):
            feature = str(row["feature"])
            concept = str(row["concept"])
            feature_label = display_feature_label(dataset, feature, concept)
            concept_label = display_concept_label(dataset, feature, concept)
            support = int(row["support"] or 0)
            feature_score = float(row["score"] or 0.0)
            feature_xy = (0.13, 0.50)
            concept_xy = (0.34, 0.50)
            draw_node(ax, feature_xy, 0.055, feature_label, *feature_style, fontsize=4.95)
            draw_node(ax, concept_xy, 0.061, concept_label, *concept_style, fontsize=4.9)
            draw_edge(
                ax,
                feature_xy,
                concept_xy,
                mapping_edge_label(display_feature_relation(dataset, feature, str(row["feature_relation"])), float(row["score"] or 0.0)),
                "#0284c7",
                rad=0.0,
                weight=feature_score,
                label_xy=(0.235, 0.325),
            )

            bridges = list(row["bridges"] or [])[:2]
            direct_edges = list(row["direct"] or [])[: max(0, 2 - len(bridges))]
            path_pmids = [list(bridge["pmids"]) for bridge in bridges] + [list(pmids) for _, pmids in direct_edges]
            path_weights = displayed_path_contributions(feature_score, path_pmids)
            node_count = len(bridges) + len(direct_edges)
            offsets = np.linspace(0.75, 0.29, max(node_count, 1))
            for j, bridge in enumerate(bridges):
                y = float(offsets[j])
                bridge_xy = (0.58, y)
                bridge_weight = float(path_weights[j])
                label_offset = 0.040 if y > concept_xy[1] else -0.040
                label_xy_a, label_rot_a = edge_label_pose(concept_xy, bridge_xy, t=0.48, offset=label_offset)
                label_xy_b, label_rot_b = edge_label_pose(bridge_xy, outcome_xy, t=0.52, offset=label_offset)
                draw_node(ax, bridge_xy, 0.052, display_bridge_label(dataset, str(bridge["name"])), *concept_style, fontsize=4.55)
                draw_edge(
                    ax,
                    concept_xy,
                    bridge_xy,
                    relation_label(str(bridge["feature_relation"]), bridge_weight),
                    "#16a34a",
                    rad=0.12 if y > concept_xy[1] else -0.12,
                    weight=bridge_weight,
                    label_xy=label_xy_a,
                    label_rotation=label_rot_a,
                )
                draw_edge(
                    ax,
                    bridge_xy,
                    outcome_xy,
                    weighted_path_label(str(bridge["outcome_relation"]), bridge_weight),
                    "#16a34a",
                    rad=-0.13 if y > outcome_xy[1] else 0.13,
                    weight=bridge_weight,
                    label_xy=label_xy_b,
                    label_rotation=label_rot_b,
                )
            for k, (relation, pmids) in enumerate(direct_edges):
                y = float(offsets[len(bridges) + k])
                direct_weight = float(path_weights[len(bridges) + k])
                label_offset = 0.040 if y > concept_xy[1] else -0.040
                label_xy, label_rot = edge_label_pose(concept_xy, outcome_xy, t=0.50, offset=label_offset)
                draw_edge(
                    ax,
                    concept_xy,
                    outcome_xy,
                    weighted_path_label(str(relation), direct_weight),
                    "#16a34a",
                    rad=0.12 if y < outcome_xy[1] else -0.12,
                    weight=direct_weight,
                    label_xy=label_xy,
                    label_rotation=label_rot,
                )
    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=feature_style[0], markeredgecolor=feature_style[1], markeredgewidth=1.35, markersize=6.5, label="Feature"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=concept_style[0], markeredgecolor=concept_style[1], markeredgewidth=1.35, markersize=6.5, label="Canonical concept"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=outcome_style[0], markeredgecolor=outcome_style[1], markeredgewidth=1.35, markersize=6.5, label="Outcome"),
    ]
    legend = fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.004),
        ncol=3,
        frameon=True,
        fancybox=True,
        fontsize=6.1,
        handletextpad=0.25,
        columnspacing=0.55,
    )
    legend.get_frame().set_facecolor("#ffffffee")
    legend.get_frame().set_edgecolor("#e5e7eb")
    legend.get_frame().set_linewidth(0.7)

    fig.savefig(PLOTS_DIR / "representative_kg_subgraphs.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def plot_kg_data_agreement() -> None:
    import matplotlib.pyplot as plt

    setup_style()
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(14.0, 5.2), constrained_layout=True)
    for ax, dataset in zip(axes.ravel(), DATASETS, strict=False):
        features, kg, data, ka = collect_scores(dataset)
        x = np.asarray([data.get(name, 0.0) for name in features], dtype=float)
        y = np.asarray([kg.get(name, 0.0) for name in features], dtype=float)
        c = np.asarray([ka.get(name, 0.0) for name in features], dtype=float)
        sizes = 28 + 180 * c
        sc = ax.scatter(x, y, c=c, s=sizes, cmap="Reds", edgecolor="white", linewidth=0.6, alpha=0.90)
        ax.plot([0, 1], [0, 1], color="#cbd5e1", lw=1.2, ls="--", zorder=0)
        rho = spearman_like(x, y)
        ax.text(0.04, 0.93, f"rank agreement {rho:.2f}", transform=ax.transAxes, fontsize=9.5, va="top", color=INK, bbox={"boxstyle": "round,pad=0.28", "fc": "white", "ec": "#e5e7eb"})
        top = sorted(features, key=lambda name: ka.get(name, 0.0), reverse=True)[:2]
        for name in top:
            ax.annotate(shorten_feature(name, 15), (data.get(name, 0.0), kg.get(name, 0.0)), fontsize=8, xytext=(5, 4), textcoords="offset points", color=INK)
        ax.set_title(dataset, fontsize=14, fontweight="bold", color=INK)
        ax.set_xlim(-0.03, 1.05)
        ax.set_ylim(-0.03, 1.05)
        ax.grid(alpha=0.25, color=GRID)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Data-driven Enriched RSF weight", fontsize=10, color=MUTED)
        ax.set_ylabel("Literature KG prior", fontsize=10, color=MUTED)
    cbar = fig.colorbar(sc, ax=axes.ravel().tolist(), shrink=0.78, pad=0.02)
    cbar.set_label("SKARF final prior", fontsize=10, color=MUTED)
    fig.suptitle("Where Literature and Data Agree: KG Priors vs. Enriched RSF Signal", fontsize=17, fontweight="bold", color=INK)
    fig.savefig(PLOTS_DIR / "kg_data_agreement.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_feature_weight_case_study()
    plot_kg_evidence_coverage()
    plot_kg_coverage_diagnostics()
    plot_representative_kg_subgraphs()
    plot_kg_data_agreement()
    for name in [
        "feature_weight_case_study.png",
        "kg_evidence_coverage.png",
        "kg_coverage_diagnostics.png",
        "representative_kg_subgraphs.png",
        "kg_data_agreement.png",
    ]:
        print(PLOTS_DIR / name)


if __name__ == "__main__":
    main()
