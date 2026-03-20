#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

# Disable tokenizer parallel worker setup because that path was unstable in this environment.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Keep Hugging Face downloads on the simpler default code path while debugging large-model loads.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

DEFAULT_CONFIG_PATH = Path("config/llm_config.json")


@dataclass(frozen=True)
class ModelSpec:
    """Configuration for one supported LLM backend."""

    key: str
    model_id: str
    runner: str


@dataclass
class LoadedModel:
    """Loaded model assets reused across multiple feature queries."""

    model_key: str
    runner: str
    model_id: str
    tokenizer: object
    model: object
    device: str
    max_length: int


@dataclass
class ModelResult:
    """Normalized result payload returned for one full model query."""

    dataset: str
    model_key: str
    features: List[str]
    outcome: str
    penalties: List[float]
    response_text: str
    error: Optional[str] = None


@dataclass(frozen=True)
class FeatureSpec:
    """Feature code and human-readable description used in prompts."""

    name: str
    description: str


@dataclass(frozen=True)
class RunConfig:
    """Runtime configuration loaded from JSON."""

    dataset: str
    features: List[FeatureSpec]
    outcome: str
    models: List[str]
    model_ids: Dict[str, str]
    max_length: Optional[int]
    max_new_tokens: int
    temperature: float
    output_json: str


def format_feature_list(features: List[FeatureSpec]) -> str:
    """Render the ordered feature list included in the prompt."""

    return "\n".join(
        f"{idx}. {feature.name}: {feature.description}" for idx, feature in enumerate(features, start=1)
    )


def build_prompt(dataset: str, features: List[FeatureSpec], outcome: str) -> str:
    """Build a single ordered prompt that scores all features at once."""

    return (
        "You are a biomedical expert assisting with penalized survival modeling.\n"
        "\n"
        "Background:\n"
        f'We have a biomedical dataset named "{dataset}" with {len(features)} candidate features.\n'
        f'We want to build a penalized survival model for the outcome "{outcome}".\n'
        "\n"
        "Task:\n"
        f'Assign each feature on the following list a penalty score between 0.0 and 1.0 based on its importance for predicting "{outcome}".\n'
        "A lower penalty score, such as 0.1, indicates a feature that is highly informative for prediction.\n"
        "A higher penalty score, such as 1.0, indicates relatively lower importance.\n"
        "The scores must reflect relative importance across the listed features.\n"
        "Use lower penalties for the most important predictors and higher penalties for weaker predictors.\n"
        "The assigned penalties should encode a feature importance ranking.\n"
        "If multiple features are similarly important, they may be close, but not all identical.\n"
        "Rely only on established evidence or strong biological or clinical rationale based on the features' descriptions.\n"
        "\n"
        "Formatting:\n"
        f"Return exactly {len(features)} floating-point penalty values in the exact same order as the feature list.\n"
        "Return exactly one valid JSON object with two keys: \"features\" and \"penalties\".\n"
        "The \"features\" value must repeat the feature names in the exact same order as provided.\n"
        "The \"penalties\" value must be a JSON array of floats between 0.0 and 1.0.\n"
        "Do not add explanations, notes, or extra text.\n"
        "\n"
        "Feature list:\n"
        f"{format_feature_list(features)}\n"
        "\n"
        "JSON object:"
    )


def normalize_text(text: str) -> str:
    """Normalize whitespace in parsed text without rewriting content."""

    text = " ".join(text.strip().split())
    return text


def strip_response_prefix(text: str) -> str:
    """Drop the echoed prompt if the model repeats the instruction template."""

    for marker in ("### Response:", "Response:", "JSON array:", "JSON object:"):
        if marker in text:
            return text.split(marker, 1)[1].strip()
    return text.strip()


def normalize_penalty_score(value) -> Optional[float]:
    """Parse a numeric penalty score and clamp it to the [0.1, 1.0] range."""

    try:
        score = float(str(value).replace("%", "").strip())
    except (TypeError, ValueError):
        return None
    if 1.0 < score <= 100.0:
        score /= 100.0
    return max(0.1, min(1.0, score))


def parse_feature_scores(text: str, features: List[FeatureSpec]) -> tuple[List[Optional[float]], str]:
    """Extract one penalty score per feature from the model output."""

    clean_text = strip_response_prefix(text)
    values: List[Optional[float]] = []

    object_match = re.search(r"\{[\s\S]*\}", clean_text)
    if object_match:
        try:
            payload = json.loads(object_match.group(0))
            if isinstance(payload, dict):
                penalties = payload.get("penalties")
                payload_features = payload.get("features")
                if isinstance(penalties, list):
                    if isinstance(payload_features, list):
                        normalized_features = [str(x).strip() for x in payload_features]
                        expected_features = [feature.name for feature in features]
                        if normalized_features != expected_features:
                            raise ValueError("Feature order in response does not match requested feature list.")
                    values = [normalize_penalty_score(item) for item in penalties]
        except (json.JSONDecodeError, ValueError):
            values = []

    array_match = re.search(r"\[[\s\S]*?\]", clean_text)
    if (not values) and array_match:
        try:
            payload = json.loads(array_match.group(0))
            if isinstance(payload, list):
                values = [normalize_penalty_score(item) for item in payload]
        except json.JSONDecodeError:
            values = []

    if not values:
        number_matches = re.findall(r"-?[0-9]*\.?[0-9]+", clean_text)
        values = [normalize_penalty_score(item) for item in number_matches]

    scores: List[Optional[float]] = []
    for feature_idx in range(len(features)):
        score = values[feature_idx] if feature_idx < len(values) else None
        scores.append(score)
    return scores, (normalize_text(clean_text) if clean_text else "")


def fill_missing_penalty_scores(scores: List[Optional[float]], default: float = 1.0) -> List[float]:
    """Replace any missing score with the maximum penalty."""

    fallback = float(default)
    return [fallback if score is None else float(score) for score in scores]


def validate_penalty_scores(scores: List[Optional[float]]) -> Optional[str]:
    """Return an error string if the parsed penalty list is incomplete or degenerate."""

    if any(score is None for score in scores):
        return "Could not parse a complete penalty list from model output."

    numeric_scores = [float(score) for score in scores if score is not None]
    if not numeric_scores:
        return "Could not parse a complete penalty list from model output."

    unique_count = len({round(score, 4) for score in numeric_scores})
    if unique_count <= 1:
        return "Degenerate penalty list: all features received the same score."

    if max(numeric_scores) - min(numeric_scores) < 0.05:
        return "Degenerate penalty list: score range is too narrow to reflect relative importance."

    return None


def load_config(config_path: Path) -> RunConfig:
    """Load and validate the JSON config used for the current run."""

    payload = json.loads(config_path.read_text())
    feature_specs: List[FeatureSpec] = []
    for item in payload["features"]:
        if isinstance(item, str):
            feature_name = str(item).strip()
            if feature_name:
                feature_specs.append(FeatureSpec(name=feature_name, description=feature_name))
            continue
        if isinstance(item, dict):
            feature_name = str(item.get("name", "")).strip()
            feature_description = str(item.get("description", "")).strip()
            if feature_name:
                feature_specs.append(
                    FeatureSpec(
                        name=feature_name,
                        description=feature_description or feature_name,
                    )
                )
            continue
        raise TypeError("Each feature must be a string or an object with name/description.")
    return RunConfig(
        dataset=str(payload["dataset"]).strip(),
        features=feature_specs,
        outcome=str(payload["outcome"]).strip(),
        models=[str(x).strip() for x in payload["models"] if str(x).strip()],
        model_ids={str(k).strip(): str(v).strip() for k, v in payload["model_ids"].items()},
        max_length=(int(payload["max_length"]) if payload.get("max_length") is not None else None),
        max_new_tokens=int(payload.get("max_new_tokens", 256)),
        temperature=float(payload.get("temperature", 0.0)),
        output_json=str(payload.get("output_json", "results/llm_apoe4.json")).strip(),
    )


def load_hf_causal_lm(model_key: str, model_id: str, requested_max_length: Optional[int] = None) -> LoadedModel:
    """Load a Hugging Face causal LM once so it can be reused across features."""

    import torch
    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(model_id, use_fast=False)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_kwargs = {"low_cpu_mem_usage": True}
    if device == "cuda":
        model_kwargs["dtype"] = torch.float16

    model = transformers.AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    model = model.to(device)
    model.eval()
    model_max_length = int(
        getattr(model.config, "max_position_embeddings", 0)
        or getattr(model.config, "n_positions", 0)
        or getattr(tokenizer, "model_max_length", 0)
        or 2048
    )
    max_length = requested_max_length if requested_max_length is not None else model_max_length
    tokenizer.model_max_length = max_length
    return LoadedModel(
        model_key=model_key,
        runner="hf_causal_lm",
        model_id=model_id,
        tokenizer=tokenizer,
        model=model,
        device=device,
        max_length=max_length,
    )


def infer_hf_causal_lm(
    loaded_model: LoadedModel,
    dataset: str,
    features: List[FeatureSpec],
    outcome: str,
    max_new_tokens: int,
    temperature: float,
) -> List[ModelResult]:
    """Run one ordered feature-scoring prompt against a preloaded Hugging Face causal LM."""

    import torch

    prompt = build_prompt(dataset, features, outcome)
    model_inputs = loaded_model.tokenizer([prompt], return_tensors="pt")
    prompt_tokens = int(model_inputs["input_ids"].shape[1])
    if prompt_tokens > loaded_model.max_length:
        raise ValueError(
            f"Prompt token length {prompt_tokens} exceeds configured/model max_length {loaded_model.max_length}. "
            "Shorten the prompt or increase max_length in config if the model supports it."
        )
    model_inputs = {k: v.to(loaded_model.device) for k, v in model_inputs.items()}
    do_sample = float(temperature) > 0.0
    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": loaded_model.tokenizer.pad_token_id,
    }
    if do_sample:
        generation_kwargs["temperature"] = float(temperature)

    with torch.inference_mode():
        generated = loaded_model.model.generate(
            model_inputs["input_ids"],
            attention_mask=model_inputs.get("attention_mask"),
            **generation_kwargs,
        )

    prompt_len = model_inputs["input_ids"].shape[1]
    generated_only = generated[:, prompt_len:]
    output_text = loaded_model.tokenizer.batch_decode(generated_only, skip_special_tokens=True)[0]
    parsed_scores_raw, response_text = parse_feature_scores(output_text, features)
    error = validate_penalty_scores(parsed_scores_raw)
    parsed_scores = fill_missing_penalty_scores(parsed_scores_raw, default=1.0)
    return [
        ModelResult(
            dataset=dataset,
            model_key=loaded_model.model_key,
            features=[feature.name for feature in features],
            outcome=outcome,
            penalties=parsed_scores,
            response_text=response_text or normalize_text(output_text) or "No response returned.",
            error=error,
        )
    ]


def build_model_specs(config: RunConfig) -> Dict[str, ModelSpec]:
    """Return the supported model registry for this run."""

    return {
        "pmc_llama": ModelSpec(
            key="pmc_llama",
            model_id=config.model_ids["pmc_llama"],
            runner="hf_causal_lm",
        ),
    }


def available_loaders() -> Dict[str, Callable[[str, str, Optional[int]], LoadedModel]]:
    """Map runner names to model-loading functions."""

    return {
        "hf_causal_lm": load_hf_causal_lm,
    }


def available_inferencers() -> Dict[str, Callable[[LoadedModel, str, List[str], str, int, float], List[ModelResult]]]:
    """Map runner names to inference functions over preloaded models."""

    return {
        "hf_causal_lm": infer_hf_causal_lm,
    }


def load_models(config: RunConfig, model_specs: Dict[str, ModelSpec]) -> tuple[Dict[str, LoadedModel], List[ModelResult]]:
    """Load each requested model once and collect load-time errors as results."""

    loaders = available_loaders()
    loaded_models: Dict[str, LoadedModel] = {}
    load_errors: List[ModelResult] = []

    for model_key in config.models:
        spec = model_specs.get(model_key)
        if spec is None:
            load_errors.append(
                ModelResult(
                    dataset=config.dataset,
                    model_key=model_key,
                    features=[feature.name for feature in config.features],
                    outcome=config.outcome,
                    penalties=[1.0] * len(config.features),
                    response_text="",
                    error=f"unsupported model key: {model_key}",
                )
            )
            continue

        try:
            loader = loaders[spec.runner]
            loaded_models[model_key] = loader(spec.key, spec.model_id, config.max_length)
        except Exception as exc:
            load_errors.append(
                ModelResult(
                    dataset=config.dataset,
                    model_key=model_key,
                    features=[feature.name for feature in config.features],
                    outcome=config.outcome,
                    penalties=[1.0] * len(config.features),
                    response_text="",
                    error=str(exc),
                )
            )

    return loaded_models, load_errors


def run_models(config: RunConfig, loaded_models: Dict[str, LoadedModel], load_errors: List[ModelResult]) -> List[ModelResult]:
    """Run all requested models over the full feature list using preloaded assets."""

    inferencers = available_inferencers()
    results: List[ModelResult] = []
    results.extend(load_errors)

    for model_key in config.models:
        loaded_model = loaded_models.get(model_key)
        if loaded_model is None:
            continue

        try:
            inferencer = inferencers[loaded_model.runner]
            results.extend(
                inferencer(
                    loaded_model,
                    config.dataset,
                    config.features,
                    config.outcome,
                    config.max_new_tokens,
                    config.temperature,
                )
            )
        except Exception as exc:
            results.append(
                ModelResult(
                    dataset=config.dataset,
                    model_key=model_key,
                    features=[feature.name for feature in config.features],
                    outcome=config.outcome,
                    penalties=[1.0] * len(config.features),
                    response_text="",
                    error=str(exc),
                )
            )

    return results


def save_results(results: List[ModelResult], output_json: Path) -> None:
    """Persist results to JSON so later runs can be compared programmatically."""

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps([asdict(x) for x in results], indent=2) + "\n")


def build_argparser() -> argparse.ArgumentParser:
    """Define the CLI for question, model selection, and output settings."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--list-models", action="store_true")
    return parser


def main() -> None:
    """Parse CLI args, run the requested models, then print and save results."""

    args = build_argparser().parse_args() 
    config = load_config(Path(args.config))
    model_specs = build_model_specs(config)

    if args.list_models:
        for key, spec in model_specs.items():
            print(f"{key}: runner={spec.runner} model_id={spec.model_id}")

    loaded_models, load_errors = load_models(config, model_specs)
    results = run_models(config, loaded_models, load_errors)
    save_results(results, Path(config.output_json))


if __name__ == "__main__":
    main()
