from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

from docx2txt import process as docx_to_text
from pypdf import PdfReader

from .config import DATASETS_DIR, UPLOADS_DIR


@dataclass
class DatasetRecord:
    text: str


def _read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _read_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _read_pdf(path)
    if suffix == ".docx":
        return docx_to_text(str(path))
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str, max_chars: int = 1800) -> list[str]:
    paragraphs = [p.strip() for p in text.replace("\r\n", "\n").split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if len(current) + len(paragraph) + 2 <= max_chars:
            current = f"{current}\n\n{paragraph}".strip()
        else:
            if current:
                chunks.append(current)
            current = paragraph[:max_chars]
    if current:
        chunks.append(current)
    return chunks or [text[:max_chars].strip()] if text.strip() else []


def qa_to_text(question: str, answer: str) -> str:
    return f"### Question\n{question.strip()}\n\n### Answer\n{answer.strip()}"


def save_upload(filename: str, content: bytes) -> Path:
    target = UPLOADS_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{Path(filename).name}"
    target.write_bytes(content)
    return target


def build_dataset(
    name: str,
    mode: str,
    pure_text: str = "",
    qa_items: Iterable[dict] | None = None,
    uploaded_paths: Iterable[Path] | None = None,
) -> dict:
    records: list[DatasetRecord] = []

    if mode == "text" and pure_text.strip():
        records.extend(DatasetRecord(text=chunk) for chunk in chunk_text(pure_text))
    elif mode == "qa":
        for item in qa_items or []:
            question = str(item.get("question", "")).strip()
            answer = str(item.get("answer", "")).strip()
            if question and answer:
                records.append(DatasetRecord(text=qa_to_text(question, answer)))
    elif mode == "documents":
        for path in uploaded_paths or []:
            text = _read_file(path)
            records.extend(DatasetRecord(text=chunk) for chunk in chunk_text(text))

    if not records:
        raise ValueError("No usable training text was provided.")

    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name).strip("_")
    dataset_dir = DATASETS_DIR / (safe or datetime.now().strftime("dataset_%Y%m%d_%H%M%S"))
    dataset_dir.mkdir(parents=True, exist_ok=True)
    dataset_file = dataset_dir / "train.jsonl"
    with dataset_file.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps({"text": record.text}, ensure_ascii=False) + "\n")

    meta = {
        "name": dataset_dir.name,
        "mode": mode,
        "records": len(records),
        "path": str(dataset_file),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    (dataset_dir / "atelier_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def list_datasets() -> list[dict]:
    items = []
    for path in sorted(DATASETS_DIR.glob("*")):
        meta = path / "atelier_meta.json"
        if meta.exists():
            items.append(json.loads(meta.read_text(encoding="utf-8")))
    return items
