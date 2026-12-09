"""Submit a held-out batch through HTTP and display its predictions."""
import json
import time
from urllib.request import Request, urlopen
from uuid import uuid4

from worker import digit_split

BASE_URL = "http://127.0.0.1:8000"


def request(path, **kwargs):
    with urlopen(Request(f"{BASE_URL}{path}", **kwargs), timeout=5) as response:
        return json.load(response)


def main():
    _, test_images, _, test_labels = digit_split()
    payload = json.dumps({"images": test_images[:10].astype(int).tolist()}).encode()
    headers = {"Content-Type": "application/json", "Idempotency-Key": uuid4().hex}
    first = request("/jobs", data=payload, headers=headers)
    replay = request("/jobs", data=payload, headers=headers)
    if first != replay:
        raise RuntimeError("Duplicate submission created a second job")

    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        job = request(f"/jobs/{first['id']}")
        if job["status"] == "succeeded":
            print("Expected:   ", test_labels[:10].tolist())
            print("Predictions:", job["result"])
            print(f"Job {job['id']} completed in {job['attempts']} attempt(s).")
            return
        if job["status"] == "failed":
            raise RuntimeError(job["error"])
        time.sleep(0.25)
    raise TimeoutError("Job did not finish. Check that the worker is running.")


if __name__ == "__main__":
    main()
