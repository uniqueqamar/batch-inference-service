"""HTTP endpoints for submitting jobs and retrieving their results."""
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, Field

from queue_store import IdempotencyConflict, Queue

Pixel = Annotated[int, Field(strict=True, ge=0, le=16)]
Image = Annotated[list[Pixel], Field(min_length=64, max_length=64)]


class Batch(BaseModel):
    images: Annotated[list[Image], Field(min_length=1, max_length=100)]


class Submission(BaseModel):
    id: str


class Job(BaseModel):
    id: str
    status: Literal["queued", "running", "succeeded", "failed"]
    attempts: int
    result: list[int] | None
    error: str | None


def create_app(queue=None):
    queue = queue or Queue()

    @asynccontextmanager
    async def lifespan(app):
        queue.initialize()
        yield

    app = FastAPI(title="Batch Inference Service", version="0.1.0", lifespan=lifespan)

    @app.post("/jobs", response_model=Submission, status_code=202)
    def submit(batch: Batch, response: Response,
               idempotency_key: Annotated[str | None, Header(min_length=1, max_length=128)] = None):
        try:
            job_id = queue.submit(batch.images, idempotency_key)
        except IdempotencyConflict:
            raise HTTPException(409, "Idempotency key already used for a different batch") from None
        response.headers["Location"] = f"/jobs/{job_id}"
        return Submission(id=job_id)

    @app.get("/jobs/{job_id}", response_model=Job)
    def get(job_id: str):
        job = queue.get(job_id)
        if job is None:
            raise HTTPException(404, "Job not found")
        return job

    return app


app = create_app()
