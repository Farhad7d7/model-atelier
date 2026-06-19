from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from .config import DATASETS_DIR
from .downloader import validate_model_folder
from .jobs import Job
from .registry import adapter_path, model_path
from .tokenizers import load_tokenizer


def _target_modules(model_id: str) -> list[str]:
    lower = model_id.lower()
    if "gpt2" in lower:
        return ["c_attn", "c_proj", "c_fc"]
    if "phi-3" in lower or "phi-3.5" in lower:
        return ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]
    return ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _tokenize_dataset(dataset_file: Path, tokenizer, max_length: int):
    dataset = load_dataset("json", data_files=str(dataset_file), split="train")

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    return dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)


def train_lora(
    job: Job,
    model_id: str,
    dataset_name: str,
    adapter_name: str,
    epochs: int = 1,
    learning_rate: float = 2e-4,
    batch_size: int = 1,
    gradient_accumulation_steps: int = 4,
    max_length: int = 768,
) -> dict:
    base_path = model_path(model_id)
    if not base_path.exists():
        raise FileNotFoundError(f"Model is not downloaded yet: {model_id}")
    validate_model_folder(base_path)

    dataset_file = DATASETS_DIR / dataset_name / "train.jsonl"
    if not dataset_file.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_name}")

    output_dir = adapter_path(adapter_name)
    output_dir.mkdir(parents=True, exist_ok=True)

    job.message = "Loading tokenizer"
    tokenizer = load_tokenizer(base_path)

    job.message = "Loading base model"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        str(base_path),
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    model.config.use_cache = False

    job.message = "Preparing LoRA adapter"
    config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=_target_modules(model_id),
    )
    model = get_peft_model(model, config)

    job.message = "Tokenizing dataset"
    tokenized = _tokenize_dataset(dataset_file, tokenizer, max_length)

    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        logging_steps=1,
        save_strategy="epoch",
        report_to=[],
        fp16=torch.cuda.is_available(),
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )

    job.message = "Training"
    train_result = trainer.train()
    job.message = "Saving adapter"
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    meta = {
        "name": output_dir.name,
        "adapter_name": adapter_name,
        "model_id": model_id,
        "dataset_name": dataset_name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "epochs": epochs,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "max_length": max_length,
        "optimizer_steps": trainer.state.global_step,
        "train_loss": train_result.metrics.get("train_loss"),
    }
    (output_dir / "atelier_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"adapter": str(output_dir), "meta": meta}
