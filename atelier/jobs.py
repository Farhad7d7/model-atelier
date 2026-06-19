from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable


@dataclass
class Job:
    id: str
    kind: str
    key: str
    status: str = "queued"
    message: str = "Queued"
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    result: dict | None = None
    error: str | None = None

    def as_dict(self) -> dict:
        return self.__dict__.copy()


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def create(self, kind: str, key: str, target: Callable[[Job], dict | None]) -> tuple[Job, bool]:
        with self._lock:
            for job in self._jobs.values():
                if job.key == key and job.status in {"queued", "running"}:
                    return job, False

            job = Job(id=str(uuid.uuid4()), kind=kind, key=key)
            self._jobs[job.id] = job

        thread = threading.Thread(target=self._run, args=(job, target), daemon=True)
        thread.start()
        return job, True

    def create_unkeyed(self, kind: str, target: Callable[[Job], dict | None]) -> Job:
        job = Job(id=str(uuid.uuid4()), kind=kind, key=f"{kind}:{uuid.uuid4()}")
        with self._lock:
            self._jobs[job.id] = job

        thread = threading.Thread(target=self._run, args=(job, target), daemon=True)
        thread.start()
        return job

    def _run(self, job: Job, target: Callable[[Job], dict | None]) -> None:
        self.update(job.id, status="running", message="Running")
        try:
            result = target(job)
            self.update(job.id, status="completed", message="Completed", result=result or {})
        except Exception as exc:  # noqa: BLE001 - surface background job failures to UI
            self.update(job.id, status="failed", message="Failed", error=str(exc))

    def update(self, job_id: str, **changes: object) -> None:
        with self._lock:
            job = self._jobs[job_id]
            for key, value in changes.items():
                setattr(job, key, value)
            job.updated_at = datetime.now().isoformat(timespec="seconds")

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.as_dict() if job else None

    def list(self) -> list[dict]:
        with self._lock:
            return [
                job.as_dict()
                for job in sorted(
                    self._jobs.values(),
                    key=lambda item: item.created_at,
                    reverse=True,
                )
            ]

    def active(self) -> list[dict]:
        return [job for job in self.list() if job["status"] in {"queued", "running"}]


jobs = JobStore()
