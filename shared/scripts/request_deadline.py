import threading
import time


class HardDeadlineExceeded(TimeoutError):
    pass


class RequestCancelled(RuntimeError):
    pass


class RequestDeadline:
    def __init__(self, deadline, stop_event=None, poll_interval=0.05):
        self.deadline = float(deadline)
        self.stop_event = stop_event
        self.poll_interval = poll_interval
        self.reason = None
        self.cancelled_at = None
        self._done = threading.Event()
        self._lock = threading.Lock()
        self._resources = []
        self._thread = threading.Thread(target=self._watch, name="request-deadline", daemon=True)
        self._thread.start()

    def _close_resources(self):
        with self._lock:
            resources = list(reversed(self._resources))
        for resource in resources:
            try:
                resource.close()
            except Exception:
                pass

    def _cancel(self, reason):
        with self._lock:
            if self.reason is None:
                self.reason = reason
                self.cancelled_at = time.perf_counter()
            resources = list(reversed(self._resources))
        for resource in resources:
            try:
                resource.close()
            except Exception:
                pass

    def _watch(self):
        while not self._done.wait(min(self.poll_interval, max(0.0, self.deadline - time.perf_counter()))):
            if self.stop_event is not None and self.stop_event.is_set():
                self._cancel("cancelled")
                return
            if time.perf_counter() >= self.deadline:
                self._cancel("deadline")
                return
        if not self._done.is_set():
            return

    def register(self, resource):
        with self._lock:
            self._resources.append(resource)
            reason = self.reason
        if reason is not None:
            try:
                resource.close()
            except Exception:
                pass
            self.check()

    def check(self):
        if self.reason == "deadline":
            raise HardDeadlineExceeded("Hard request deadline exceeded")
        if self.reason == "cancelled":
            raise RequestCancelled("Request cancelled")
        if self.stop_event is not None and self.stop_event.is_set():
            self._cancel("cancelled")
            raise RequestCancelled("Request cancelled")
        if time.perf_counter() >= self.deadline:
            self._cancel("deadline")
            raise HardDeadlineExceeded("Hard request deadline exceeded")

    def remaining(self):
        self.check()
        remaining = self.deadline - time.perf_counter()
        if remaining <= 0:
            self._cancel("deadline")
            raise HardDeadlineExceeded("Hard request deadline exceeded")
        return remaining

    def close(self):
        self._done.set()
        self._thread.join(timeout=1.0)
