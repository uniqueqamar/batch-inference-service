# Batch Inference Service

A FastAPI service that accepts batches of handwritten-digit images, stores jobs in SQLite, and returns predictions from a separate scikit-learn worker. The digits dataset ships with scikit-learn, so the demo needs no dataset download or GPU.

## Run locally

Use Python 3.10 or later and SQLite 3.35 or later. SQLite must support `RETURNING`.

```sh
git clone https://github.com/uniqueqamar/batch-inference-service.git
cd batch-inference-service
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn api:app
```

In two other terminals, from the same project directory and with the virtual environment activated, run the worker and demo respectively.

```sh
python worker.py
```

```sh
python demo.py
```

Swagger UI is available at http://127.0.0.1:8000/docs. Set `BATCH_DB` to use a different SQLite file and give both processes the same path.

## How jobs work

- `POST /jobs` validates 1–100 images, each containing 64 integer pixels in the range 0–16. It returns HTTP 202 and a `Location` header for polling.
- An optional `Idempotency-Key` lets the client safely resubmit the same batch. Reusing the key for a different batch returns HTTP 409.
- The worker claims jobs in an atomic SQLite write transaction. An unfinished job can be reclaimed after its 30-second lease expires. The attempt number and lease guard prevent a stale worker from overwriting a newer attempt.
- Prediction errors retry after one and two seconds. A job ends in failure after three unsuccessful attempts. Running the task more than once is possible after a crash or lease expiry, so the worker keeps prediction free of external side effects.
- `GET /jobs/{id}` returns the job state and its ordered predictions when ready.

The demo replays a submission and then checks the result on ten held-out examples. The worker trains a small SVM at startup using a fixed, stratified train/test split. This is a local prototype with a single SQLite database and a fixed lease suited to these small batches.

## Tests

```sh
python -m unittest -v
```

Tests cover the HTTP-to-worker flow, validation and idempotency, concurrent claims, expired worker leases, stale writes, and retry limits.

## Example run

With the worker paused, a submitted batch stays queued. Resubmitting an identical batch with the same idempotency key returns the existing job ID. After the worker starts, the job moves to `succeeded` with the predictions in input order.

```text
Expected:    [5, 2, 8, 1, 7, 2, 6, 2, 6, 5]
Predictions: [5, 2, 8, 1, 7, 2, 6, 2, 6, 5]
```
