from __future__ import annotations

from huggingface_hub import snapshot_download

from .jobs import Job
from .registry import model_path


def _has_any_file(target, patterns: list[str]) -> bool:
    return any(target.glob(pattern) for pattern in patterns)


def validate_model_folder(target) -> None:
    missing = []
    if not (target / "config.json").exists():
        missing.append("config.json")
    if not _has_any_file(target, ["*.safetensors", "pytorch_model*.bin", "model*.bin"]):
        missing.append("model weights")
    if not _has_any_file(target, ["tokenizer.json", "tokenizer.model", "vocab.json"]):
        missing.append("tokenizer files")

    if missing:
        raise RuntimeError(
            f"Downloaded model folder is incomplete: {', '.join(missing)}. "
            "Click Download again, or delete the model folder and retry if the network was interrupted."
        )


def download_model(job: Job, model_id: str) -> dict:
    target = model_path(model_id)
    target.mkdir(parents=True, exist_ok=True)
    job.message = f"Downloading {model_id}"
    snapshot_download(
        repo_id=model_id,
        local_dir=str(target),
        local_dir_use_symlinks=False,
        ignore_patterns=["*.msgpack", "*.h5", "optimizer.pt", "training_args.bin"],
    )
    job.message = "Validating downloaded files"
    validate_model_folder(target)
    return {"model_id": model_id, "path": str(target)}
