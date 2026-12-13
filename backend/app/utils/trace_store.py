"""In-memory trace store with expiry, so activations never pile up."""
import threading
import time
import uuid

TTL_SECONDS = 15 * 60
MAX_TRACES = 6


class TraceStore:
    def __init__(self):
        self._d, self._lock = {}, threading.Lock()

    def _purge(self):
        now = time.time()
        for k in [k for k, (t, _) in self._d.items() if now - t > TTL_SECONDS]:
            del self._d[k]
        while len(self._d) > MAX_TRACES:
            del self._d[min(self._d, key=lambda k: self._d[k][0])]

    def put(self, data) -> str:
        with self._lock:
            tid = uuid.uuid4().hex[:12]
            self._d[tid] = (time.time(), data)
            self._purge()
            return tid

    def get(self, tid):
        with self._lock:
            self._purge()
            return self._d[tid][1]  # KeyError if missing/expired


store = TraceStore()
