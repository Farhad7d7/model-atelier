from __future__ import annotations

import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from .config import ADAPTERS_DIR
from .downloader import validate_model_folder
from .registry import model_path
from .tokenizers import load_tokenizer


class ChatSession:
    def __init__(self) -> None:
        self.model = None
        self.tokenizer = None
        self.loaded_key = ""
        self.adapter_loaded = False

    def load(self, model_id: str, adapter_name: str | None = None) -> None:
        key = f"{model_id}::{adapter_name or ''}"
        if key == self.loaded_key:
            return

        base_path = model_path(model_id)
        if not base_path.exists():
            raise FileNotFoundError(f"Model is not downloaded yet: {model_id}")
        validate_model_folder(base_path)

        self.model = None
        self.tokenizer = None
        self.adapter_loaded = False
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        tokenizer = load_tokenizer(base_path)
        model = AutoModelForCausalLM.from_pretrained(
            str(base_path),
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )

        if adapter_name:
            adapter_dir = ADAPTERS_DIR / adapter_name
            if not adapter_dir.exists():
                raise FileNotFoundError(f"Adapter not found: {adapter_name}")
            model = PeftModel.from_pretrained(model, str(adapter_dir))
            self.adapter_loaded = True

        model.eval()
        self.model = model
        self.tokenizer = tokenizer
        self.loaded_key = key

    def _generate(self, messages: list[dict], max_new_tokens: int) -> str:
        assert self.model is not None
        assert self.tokenizer is not None

        if hasattr(self.tokenizer, "apply_chat_template"):
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            parts = []
            for message in messages:
                role = message["role"].capitalize()
                parts.append(f"{role}: {message['content']}")
            parts.append("Assistant:")
            text = "\n\n".join(parts)

        inputs = self.tokenizer(text, return_tensors="pt")
        inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        decoded = self.tokenizer.decode(output[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True)
        return decoded.strip()

    def chat(self, model_id: str, prompt: str, adapter_name: str | None = None, max_new_tokens: int = 256) -> str:
        self.load(model_id, adapter_name)
        return self._generate([{"role": "user", "content": prompt}], max_new_tokens)

    def grounded_chat(
        self,
        model_id: str,
        question: str,
        context_chunks: list[dict],
        adapter_name: str | None = None,
        max_new_tokens: int = 256,
    ) -> str:
        self.load(model_id, adapter_name)
        context = "\n\n".join(
            f"[Source {index}: {chunk['source']}]\n{chunk['text']}"
            for index, chunk in enumerate(context_chunks, start=1)
        )
        system = (
            "You are a strict domain assistant. Answer only from the provided context. "
            "If the context does not contain the answer, say: "
            "\"I don't know based on the provided documents.\" "
            "Do not use outside knowledge. Cite source numbers when useful."
        )
        user = f"Context:\n{context}\n\nQuestion:\n{question}"
        return self._generate(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_new_tokens,
        )


def adapter_model_id(adapter_name: str) -> str | None:
    meta_path = ADAPTERS_DIR / adapter_name / "atelier_meta.json"
    if not meta_path.exists():
        return None
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    return meta.get("model_id")


chat_session = ChatSession()
