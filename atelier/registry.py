from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

from .config import ADAPTERS_DIR, BASE_MODELS_DIR


@dataclass(frozen=True)
class ModelSpec:
    id: str
    title: str
    size: str
    family: str
    use_case: str
    min_vram: str
    notes: str


MODEL_REGISTRY: list[ModelSpec] = [
    ModelSpec(
        id="HuggingFaceTB/SmolLM2-135M-Instruct",
        title="SmolLM2 135M Instruct",
        size="135M",
        family="SmolLM2",
        use_case="Very small test model for checking downloads, training jobs, and chat UI.",
        min_vram="CPU or 2 GB VRAM",
        notes="Tiny English-focused instruct model; best for fast pipeline tests, not quality.",
    ),
    ModelSpec(
        id="HuggingFaceTB/SmolLM2-360M-Instruct",
        title="SmolLM2 360M Instruct",
        size="360M",
        family="SmolLM2",
        use_case="Small instruct model for quick local LoRA experiments.",
        min_vram="CPU or 3 GB VRAM",
        notes="Still lightweight enough for first-run testing; better than 135M but limited.",
    ),
    ModelSpec(
        id="Qwen/Qwen2.5-0.5B-Instruct",
        title="Qwen2.5 0.5B Instruct",
        size="0.5B",
        family="Qwen",
        use_case="Fast multilingual CPU/GPU experiments and small custom assistants.",
        min_vram="4 GB recommended",
        notes="Good small multilingual option; more Persian-capable than the tiny English test models.",
    ),
    ModelSpec(
        id="HooshvareLab/gpt2-fa",
        title="HooshvareLab GPT-2 FA",
        size="~0.1B",
        family="Persian GPT-2",
        use_case="Persian text generation and Persian-domain LoRA experiments.",
        min_vram="CPU or 2 GB VRAM",
        notes="Persian-first causal LM; not chat-tuned, so use direct Persian prompts.",
    ),
    ModelSpec(
        id="bolbolzaban/gpt2-persian",
        title="Bolbolzaban GPT-2 Persian",
        size="small",
        family="Persian GPT-2",
        use_case="Persian-only text generation tests with a compact causal LM.",
        min_vram="CPU or 2 GB VRAM",
        notes="Persian training corpus, short context; useful for testing Persian fine-tuning.",
    ),
    ModelSpec(
        id="Qwen/Qwen2.5-1.5B-Instruct",
        title="Qwen2.5 1.5B Instruct",
        size="1.5B",
        family="Qwen",
        use_case="Better responses while still practical on modest GPUs.",
        min_vram="8 GB recommended",
        notes="Good default if the machine has a recent NVIDIA GPU.",
    ),
    ModelSpec(
        id="microsoft/Phi-3.5-mini-instruct",
        title="Phi-3.5 Mini Instruct",
        size="3.8B",
        family="Phi",
        use_case="Compact reasoning and instruction following.",
        min_vram="12 GB recommended",
        notes="Stronger but heavier; training may be slow on CPU.",
    ),
    ModelSpec(
        id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        title="TinyLlama 1.1B Chat",
        size="1.1B",
        family="Llama",
        use_case="Lightweight local chat and quick adapter tests.",
        min_vram="6 GB recommended",
        notes="Small and forgiving for local demos.",
    ),
]


def safe_name(model_id: str) -> str:
    return model_id.replace("/", "__").replace(":", "_")


def model_path(model_id: str) -> Path:
    return BASE_MODELS_DIR / safe_name(model_id)


def adapter_path(name: str) -> Path:
    return ADAPTERS_DIR / safe_name(name)


def model_registry_payload() -> list[dict]:
    return [asdict(spec) | {"downloaded": model_path(spec.id).exists()} for spec in MODEL_REGISTRY]


def downloaded_models() -> list[dict]:
    entries = []
    for spec in MODEL_REGISTRY:
        path = model_path(spec.id)
        if path.exists():
            entries.append(asdict(spec) | {"path": str(path), "downloaded": True})
    return entries


def trained_adapters() -> list[dict]:
    adapters = []
    for path in sorted(ADAPTERS_DIR.glob("*")):
        if path.is_dir():
            meta = path / "atelier_meta.json"
            payload = {"name": path.name, "path": str(path), "has_meta": meta.exists()}
            if meta.exists():
                payload["meta"] = json.loads(meta.read_text(encoding="utf-8"))
                checkpoints = sorted(path.glob("checkpoint-*/trainer_state.json"))
                if checkpoints and "optimizer_steps" not in payload["meta"]:
                    state = json.loads(checkpoints[-1].read_text(encoding="utf-8"))
                    payload["meta"]["optimizer_steps"] = state.get("global_step")
                    payload["meta"]["max_steps"] = state.get("max_steps")
            adapters.append(payload)
    return adapters
