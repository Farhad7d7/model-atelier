from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import WEB_DIR, ensure_dirs
from .datasets import build_dataset, list_datasets, save_upload
from .downloader import download_model
from .jobs import jobs
from .rag import build_knowledge_base, list_knowledge_bases, retrieve
from .registry import downloaded_models, model_registry_payload, trained_adapters


ensure_dirs()
app = FastAPI(title="LLM Atelier", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


class DownloadRequest(BaseModel):
    model_id: str


class DatasetRequest(BaseModel):
    name: str = Field(default="atelier_dataset")
    mode: str
    text: str = ""
    qa_items: list[dict] = Field(default_factory=list)


class TrainRequest(BaseModel):
    model_id: str
    dataset_name: str
    adapter_name: str
    epochs: int = 1
    learning_rate: float = 2e-4
    batch_size: int = 1
    gradient_accumulation_steps: int = 1
    max_length: int = 768


class ChatRequest(BaseModel):
    model_id: str | None = None
    adapter_name: str | None = None
    prompt: str
    max_new_tokens: int = 256
    knowledge_base: str | None = None
    top_k: int = 4


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/state")
def state() -> dict:
    return {
        "models": model_registry_payload(),
        "downloaded": downloaded_models(),
        "datasets": list_datasets(),
        "adapters": trained_adapters(),
        "knowledge_bases": list_knowledge_bases(),
        "jobs": jobs.list(),
        "active_jobs": jobs.active(),
    }


@app.post("/api/download")
def download(req: DownloadRequest) -> dict:
    job, created = jobs.create(
        "download",
        f"download:{req.model_id}",
        lambda active_job: download_model(active_job, req.model_id),
    )
    return job.as_dict() | {"already_running": not created}


@app.post("/api/datasets")
def create_dataset(req: DatasetRequest) -> dict:
    try:
        return build_dataset(req.name, req.mode, pure_text=req.text, qa_items=req.qa_items)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/datasets/upload")
async def create_dataset_from_upload(
    name: str = Form("uploaded_dataset"),
    files: list[UploadFile] = File(...),
) -> dict:
    paths = []
    for file in files:
        paths.append(save_upload(file.filename or "upload.txt", await file.read()))
    try:
        return build_dataset(name, "documents", uploaded_paths=paths)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/knowledge-bases/upload")
async def create_knowledge_base_from_upload(
    name: str = Form("domain_assistant"),
    files: list[UploadFile] = File(...),
) -> dict:
    paths = []
    for file in files:
        paths.append(save_upload(file.filename or "upload.txt", await file.read()))
    job, created = jobs.create(
        "knowledge",
        f"knowledge:{name}",
        lambda active_job: build_knowledge_base(active_job, name=name, uploaded_paths=paths),
    )
    return job.as_dict() | {"already_running": not created}


@app.get("/api/knowledge-bases/{name}/retrieve")
def retrieve_from_knowledge_base(name: str, q: str, top_k: int = 4) -> dict:
    return {"matches": retrieve(name, q, top_k=top_k)}


@app.post("/api/train")
def train(req: TrainRequest) -> dict:
    from .training import train_lora

    job, created = jobs.create(
        "train",
        f"train:{req.adapter_name}",
        lambda active_job: train_lora(
            active_job,
            model_id=req.model_id,
            dataset_name=req.dataset_name,
            adapter_name=req.adapter_name,
            epochs=req.epochs,
            learning_rate=req.learning_rate,
            batch_size=req.batch_size,
            gradient_accumulation_steps=req.gradient_accumulation_steps,
            max_length=req.max_length,
        ),
    )
    return job.as_dict() | {"already_running": not created}


@app.get("/api/jobs")
def list_jobs() -> dict:
    return {"jobs": jobs.list(), "active_jobs": jobs.active()}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict:
    from .inference import adapter_model_id, chat_session

    model_id = req.model_id
    if req.adapter_name:
        adapter_base = adapter_model_id(req.adapter_name)
        if not adapter_base:
            raise HTTPException(status_code=400, detail=f"Adapter metadata not found: {req.adapter_name}")
        model_id = adapter_base
    if not model_id:
        raise HTTPException(status_code=400, detail="Choose a model or adapter first.")

    metadata = {
        "mode": "grounded" if req.knowledge_base else ("adapter" if req.adapter_name else "base"),
        "model_id": model_id,
        "adapter_name": req.adapter_name,
        "knowledge_base": req.knowledge_base,
    }

    if req.knowledge_base:
        matches = retrieve(req.knowledge_base, req.prompt, top_k=req.top_k)
        best_score = matches[0]["score"] if matches else 0.0
        if best_score < 0.05:
            return {
                **metadata,
                "answer": "I don't know based on the provided documents.",
                "sources": matches,
                "grounded": True,
                "low_confidence": True,
                "adapter_loaded": False,
            }
        answer = chat_session.grounded_chat(
            model_id=model_id,
            adapter_name=req.adapter_name,
            question=req.prompt,
            context_chunks=matches,
            max_new_tokens=req.max_new_tokens,
        )
        return {
            **metadata,
            "answer": answer,
            "sources": matches,
            "grounded": True,
            "low_confidence": False,
            "adapter_loaded": chat_session.adapter_loaded,
        }

    answer = chat_session.chat(
        model_id=model_id,
        adapter_name=req.adapter_name,
        prompt=req.prompt,
        max_new_tokens=req.max_new_tokens,
    )
    return {
        **metadata,
        "answer": answer,
        "sources": [],
        "grounded": False,
        "low_confidence": False,
        "adapter_loaded": chat_session.adapter_loaded,
    }


@app.get("/{path:path}")
def spa_fallback(path: str) -> FileResponse:
    target = WEB_DIR / path
    if target.exists() and target.is_file():
        return FileResponse(target)
    return FileResponse(WEB_DIR / "index.html")


def main() -> None:
    import uvicorn

    uvicorn.run("atelier.server:app", host="127.0.0.1", port=7860, reload=False)


if __name__ == "__main__":
    main()
