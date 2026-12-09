from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from api import create_app
from queue_store import Queue
from worker import digit_split, process_one, train_model


class ServiceTests(TestCase):
    def setUp(self):
        temp = self.enterContext(TemporaryDirectory())
        self.queue = Queue(Path(temp) / "test.sqlite3")
        self.queue.initialize()

    def test_submission_and_prediction_through_api(self):
        _, held_out, _, _ = digit_split()
        images = held_out[:4].astype(int).tolist()
        payload = {"images": images}
        headers = {"Idempotency-Key": "request-1"}
        model = train_model()
        with TestClient(create_app(self.queue)) as client:
            created = client.post("/jobs", json=payload, headers=headers)
            self.assertEqual(created.status_code, 202)
            location = created.headers["Location"]
            self.assertEqual(client.get(location).json()["status"], "queued")
            self.assertEqual(client.post("/jobs", json=payload, headers=headers).json(), created.json())
            self.assertEqual(client.post("/jobs", json={"images": images[:1]}, headers=headers).status_code, 409)
            self.assertEqual(client.post("/jobs", json={"images": [[0] * 63]}).status_code, 422)
            self.assertEqual(client.get("/jobs/missing").status_code, 404)
            self.assertTrue(process_one(self.queue, model))
            job = client.get(location).json()
            self.assertEqual(job["status"], "succeeded")
            self.assertEqual(job["result"], model.predict(images).tolist())
            self.assertEqual(job["attempts"], 1)
            self.assertFalse(process_one(self.queue, model))

    def test_workers_cannot_claim_the_same_job(self):
        job_id = self.queue.submit([[0] * 64], None)
        with ThreadPoolExecutor(max_workers=8) as pool:
            claimed = list(pool.map(lambda _: self.queue.claim(), range(8)))
        self.assertEqual([job["id"] for job in claimed if job], [job_id])

    def test_reclaimed_job_rejects_stale_worker_result(self):
        with patch("queue_store.time.time") as clock:
            clock.return_value = 100
            job_id = self.queue.submit([[0] * 64], None)
            first = self.queue.claim(lease_seconds=1)
            clock.return_value = 102
            second = self.queue.claim()
            self.assertEqual(second["id"], job_id)
            self.assertEqual(second["attempts"], 2)
            self.assertFalse(self.queue.finish(first, predictions=[1]))
            self.assertTrue(self.queue.finish(second, predictions=[2]))
            self.assertEqual(self.queue.get(job_id)["result"], [2])

    def test_expired_final_attempt_is_marked_failed(self):
        with patch("queue_store.time.time") as clock:
            clock.return_value = 100
            job_id = self.queue.submit([[0] * 64], None)
            for now in (100, 101, 102):
                clock.return_value = now
                self.assertIsNotNone(self.queue.claim(lease_seconds=1))
            clock.return_value = 103
            self.assertIsNone(self.queue.claim())
            self.assertEqual(self.queue.get(job_id)["status"], "failed")

    def test_errors_back_off_then_fail(self):
        with patch("queue_store.time.time") as clock:
            clock.return_value = 100
            job_id = self.queue.submit([[0] * 64], None)
            first = self.queue.claim()
            self.assertTrue(self.queue.finish(first, error="Prediction failed"))
            self.assertIsNone(self.queue.claim())
            clock.return_value = 101
            second = self.queue.claim()
            self.assertTrue(self.queue.finish(second, error="Prediction failed"))
            clock.return_value = 102
            self.assertIsNone(self.queue.claim())
            clock.return_value = 103
            third = self.queue.claim()
            self.assertTrue(self.queue.finish(third, error="Prediction failed"))
            self.assertEqual(self.queue.get(job_id)["status"], "failed")
