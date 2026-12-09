"""Run CPU inference outside of the web server."""
import json
import logging
import time

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from queue_store import Queue

log = logging.getLogger(__name__)


def digit_split():
    data, labels = load_digits(return_X_y=True)
    return train_test_split(data, labels, test_size=0.2, random_state=42, stratify=labels)


def train_model():
    train_images, _, train_labels, _ = digit_split()
    return SVC().fit(train_images, train_labels)


def process_one(queue, model):
    job = queue.claim()
    if job is None:
        return False
    try:
        predictions = model.predict(json.loads(job["payload"])).tolist()
    except Exception:
        log.exception("Prediction failed for job %s", job["id"])
        queue.finish(job, error="Prediction failed")
    else:
        queue.finish(job, predictions=predictions)
    return True


def main():
    logging.basicConfig(level=logging.INFO)
    queue = Queue()
    queue.initialize()
    model = train_model()
    log.info("Worker ready")
    while True:
        if not process_one(queue, model):
            time.sleep(0.25)


if __name__ == "__main__":
    main()
