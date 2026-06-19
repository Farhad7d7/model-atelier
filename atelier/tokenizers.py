from __future__ import annotations

from pathlib import Path

from transformers import AutoTokenizer


def load_tokenizer(path: str | Path):
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(path), trust_remote_code=True)
    except Exception as fast_error:
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                str(path),
                trust_remote_code=True,
                use_fast=False,
            )
        except Exception as slow_error:
            raise RuntimeError(
                "Could not load this model tokenizer. Install completed dependencies should include "
                "`sentencepiece` and `tiktoken`; rerun install.bat, then retry the job. "
                f"Fast tokenizer error: {fast_error}. Slow tokenizer error: {slow_error}"
            ) from slow_error

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer
