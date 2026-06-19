from __future__ import annotations

import subprocess
import sys


MODULES = [
    "fastapi",
    "faiss",
    "uvicorn",
    "torch",
    "transformers",
    "peft",
    "datasets",
    "huggingface_hub",
    "pypdf",
    "sentencepiece",
    "tiktoken",
]


def main() -> int:
    missing = []
    for name in MODULES:
        print(f"Checking {name}...", flush=True)
        result = subprocess.run(
            [sys.executable, "-c", f"import importlib; importlib.import_module('{name}')"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=90,
        )
        if result.returncode != 0:
            missing.append(name)
    if missing:
        print("Missing modules:", ", ".join(missing))
        return 1
    print("Environment looks ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
