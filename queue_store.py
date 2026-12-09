"""SQLite-backed job storage shared by the API and worker."""
import json
import os
import sqlite3
import time
from contextlib import contextmanager
from uuid import uuid4

MAX_ATTEMPTS = 3

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    request_key TEXT UNIQUE,
    payload TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    available_at REAL NOT NULL,
    lease_until REAL,
    result TEXT,
    error TEXT
);
CREATE INDEX IF NOT EXISTS jobs_ready ON jobs(status, available_at);
"""


class IdempotencyConflict(Exception):
    pass


class Queue:
    def __init__(self, path=None):
        self.path = path or os.environ.get("BATCH_DB", "jobs.sqlite3")

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=5)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def initialize(self):
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)

    def submit(self, images, key):
        payload = json.dumps(images, separators=(",", ":"))
        now = time.time()
        with self.connect() as conn:
            row = conn.execute(
                """INSERT INTO jobs(id, request_key, payload, created_at, available_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(request_key) DO NOTHING RETURNING id""",
                (uuid4().hex, key, payload, now, now),
            ).fetchone()
            if row:
                return row["id"]
            existing = conn.execute(
                "SELECT id, payload FROM jobs WHERE request_key = ?", (key,)
            ).fetchone()
            if existing["payload"] != payload:
                raise IdempotencyConflict
            return existing["id"]

    def get(self, job_id):
        with self.connect() as conn:
            row = conn.execute(
                """SELECT id, status, attempts, result, error FROM jobs WHERE id = ?""",
                (job_id,),
            ).fetchone()
        if row is None:
            return None
        job = dict(row)
        job["result"] = json.loads(job["result"]) if job["result"] else None
        return job

    def claim(self, lease_seconds=30):
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now = time.time()
            conn.execute(
                """UPDATE jobs SET status = 'failed', lease_until = NULL,
                   error = 'Worker lease expired'
                   WHERE status = 'running' AND lease_until <= ? AND attempts >= ?""",
                (now, MAX_ATTEMPTS),
            )
            row = conn.execute(
                """UPDATE jobs SET status = 'running', attempts = attempts + 1,
                   lease_until = ?, error = NULL
                   WHERE id = (
                       SELECT id FROM jobs
                       WHERE attempts < ? AND (
                           (status = 'queued' AND available_at <= ?)
                           OR (status = 'running' AND lease_until <= ?)
                       )
                       ORDER BY available_at, created_at, id LIMIT 1
                   )
                   RETURNING id, payload, attempts""",
                (now + lease_seconds, MAX_ATTEMPTS, now, now),
            ).fetchone()
        return dict(row) if row else None

    def finish(self, job, *, predictions=None, error=None):
        attempt = job["attempts"]
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now = time.time()
            if error is None:
                status, next_run = "succeeded", now
            elif attempt >= MAX_ATTEMPTS:
                status, next_run = "failed", now
            else:
                status, next_run = "queued", now + 2 ** (attempt - 1)
            updated = conn.execute(
                """UPDATE jobs SET status = ?, available_at = ?, result = ?, error = ?,
                   lease_until = NULL
                   WHERE id = ? AND status = 'running' AND attempts = ? AND lease_until > ?""",
                (status, next_run, json.dumps(predictions), error, job["id"], attempt, now),
            )
            return updated.rowcount == 1
