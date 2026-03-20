#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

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
    probabilities: List[float]
    admissions: List[int]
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
    seed: int
    output_json: str


def build_prompt(dataset: str, feature: FeatureSpec, outcome: str) -> str:
    """Build a short prompt that scores a single feature."""

    return (
        "You are a biomedical expert assisting with penalized survival modeling.\n"
        "\n"
        "Background:\n"
        f'We have a biomedical dataset named "{dataset}".\n'
        f'We want to build a penalized survival model for the outcome "{outcome}".\n'
        "\n"
        "Task:\n"
        f'Estimate the probability between 0.0 and 1.0 that the following feature is important for predicting "{outcome}".\n'
        "Interpret 0.0 as no evidence of usefulness and 1.0 as very strong evidence of usefulness.\n"
        "Use domain knowledge and the feature description only.\n"
        "\n"
        "Formatting:\n"
        "Return exactly one valid JSON object with two keys: \"feature\" and \"probability\".\n"
        "The \"feature\" value must repeat the feature name exactly.\n"
        "The \"probability\" value must be a single float between 0.0 and 1.0.\n"
        "Do not add explanations, notes, or extra text.\n"
        "\n"
        "Feature:\n"
        f"{feature.name}: {feature.description}\n"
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


def normalize_probability(value) -> Optional[float]:
    """Parse a probability and clamp it to [0.0, 1.0]."""

    try:
        score = float(str(value).replace("%", "").strip())
    except (TypeError, ValueError):
        return None
    if 1.0 < score <= 100.0:
        score /= 100.0
    return max(0.0, min(1.0, score))


def parse_probability(text: str, feature: FeatureSpec) -> tuple[Optional[float], str]:
    """Extract one importance probability from the model output."""

    clean_text = strip_response_prefix(text)
    value: Optional[float] = None
    object_match = re.search(r"\{[\s\S]*\}", clean_text)
    if object_match:
        try:
            payload = json.loads(object_match.group(0))
            if isinstance(payload, dict):
                payload_feature = str(payload.get("feature", "")).strip()
                if payload_feature and payload_feature != feature.name:
                    raise ValueError("Feature name in response does not match requested feature.")
                value = normalize_probability(payload.get("probability"))
        except (json.JSONDecodeError, ValueError):
            value = None

    if value is None:
        number_matches = re.findall(r"-?[0-9]*\.?[0-9]+", clean_text)
        if number_matches:
            value = normalize_probability(number_matches[0])

    return value, (normalize_text(clean_text) if clean_text else "")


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
        seed=int(payload.get("seed", 42)),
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
    rng: np.random.Generator,
) -> List[ModelResult]:
    """Run one short prompt per feature and convert probabilities to sparse penalties."""

    import torch

    probabilities: List[float] = []
    admissions: List[int] = []
    response_blocks: List[str] = []
    error_messages: List[str] = []

    do_sample = float(temperature) > 0.0
    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": loaded_model.tokenizer.pad_token_id,
    }
    if do_sample:
        generation_kwargs["temperature"] = float(temperature)

    for feature in features:
        prompt = build_prompt(dataset, feature, outcome)
        model_inputs = loaded_model.tokenizer([prompt], return_tensors="pt")
        prompt_tokens = int(model_inputs["input_ids"].shape[1])
        if prompt_tokens > loaded_model.max_length:
            raise ValueError(
                f"Prompt token length {prompt_tokens} exceeds configured/model max_length {loaded_model.max_length}. "
                "Shorten the prompt or increase max_length in config if the model supports it."
            )
        model_inputs = {k: v.to(loaded_model.device) for k, v in model_inputs.items()}
        with torch.inference_mode():
            generated = loaded_model.model.generate(
                model_inputs["input_ids"],
                attention_mask=model_inputs.get("attention_mask"),
                **generation_kwargs,
            )
        prompt_len = model_inputs["input_ids"].shape[1]
        generated_only = generated[:, prompt_len:]
        output_text = loaded_model.tokenizer.batch_decode(generated_only, skip_special_tokens=True)[0]
        probability, response_text = parse_probability(output_text, feature)
        if probability is None:
            probability = 0.0
            error_messages.append(f"{feature.name}: could not parse probability")
        admitted = int(rng.binomial(1, probability))
        probabilities.append(float(probability))
        admissions.append(admitted)
        response_blocks.append(f"{feature.name}: {response_text or normalize_text(output_text) or 'No response returned.'}")

    penalties = [float(1 - admitted) for admitted in admissions]
    error = "; ".join(error_messages) if error_messages else None
    return [
        ModelResult(
            dataset=dataset,
            model_key=loaded_model.model_key,
            features=[feature.name for feature in features],
            outcome=outcome,
            penalties=penalties,
            probabilities=probabilities,
            admissions=admissions,
            response_text="\n".join(response_blocks),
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


def available_inferencers() -> Dict[str, Callable[[LoadedModel, str, List[FeatureSpec], str, int, float, np.random.Generator], List[ModelResult]]]:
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
                    probabilities=[0.0] * len(config.features),
                    admissions=[0] * len(config.features),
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
                    probabilities=[0.0] * len(config.features),
                    admissions=[0] * len(config.features),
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
    rng = np.random.default_rng(config.seed)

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
                    rng,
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
                    probabilities=[0.0] * len(config.features),
                    admissions=[0] * len(config.features),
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
