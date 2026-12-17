import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dify_lab import stream_chat, utc_now, write_json


class SlowSSEServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address):
        super().__init__(address, SlowSSEHandler)
        self.done = threading.Event()


class SlowSSEHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        return

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        events = [
            {"event": "workflow_started", "data": {}},
            {"event": "message", "answer": "first"},
        ]
        try:
            for event in events:
                self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                self.wfile.flush()
            for _ in range(200):
                if self.server.done.wait(0.1):
                    break
                self.wfile.write(b"data: " + json.dumps({"event": "message", "answer": " drip"}).encode() + b"\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass


def run_deadline_smoke(output_root):
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    server = SlowSSEServer(("127.0.0.1", 0))
    thread = threading.Thread(target=server.serve_forever, name="slow-sse-server", daemon=True)
    thread.start()
    question = {
        "question_id": "LOCAL-SLOW-SSE",
        "question_type": "precise",
        "split": "smoke",
        "fact_id": "F001",
        "parent_question_id": None,
        "question": "Local slow-stream deadline smoke",
    }
    try:
        slow = stream_chat(
            f"http://127.0.0.1:{server.server_port}", "local-smoke-token", question,
            "local-slow-stream", "deadline-smoke", timeout=0.7,
        )
        cancel_event = threading.Event()
        cancel_timer = threading.Timer(0.4, cancel_event.set)
        cancel_timer.start()
        cancelled = stream_chat(
            f"http://127.0.0.1:{server.server_port}", "local-smoke-token", question,
            "local-slow-stream", "cancellation-smoke", timeout=20, stop_event=cancel_event,
        )
        cancel_timer.cancel()
    finally:
        server.done.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    slow_recomputed = (slow["end_monotonic"] - slow["start_monotonic"]) * 1000
    cancel_recomputed = (cancelled["end_monotonic"] - cancelled["start_monotonic"]) * 1000
    checks = {
        "slow_stream_failed": not slow["success"],
        "slow_stream_deadline_error": slow["error_type"] == "HardDeadlineExceeded" and slow["timed_out"],
        "slow_stream_exited_promptly": slow["complete_ms"] < 2000,
        "slow_stream_timing_recomputed": abs(slow["complete_ms"] - slow_recomputed) < 0.001,
        "cancellation_failed": not cancelled["success"],
        "cancellation_error": cancelled["error_type"] == "RequestCancelled",
        "cancellation_exited_promptly": cancelled["complete_ms"] < 2000,
        "cancellation_timing_recomputed": abs(cancelled["complete_ms"] - cancel_recomputed) < 0.001,
    }
    result = {
        "captured_at": utc_now(),
        "scenario": "Real local HTTP SSE with continuous 100 ms drips; 700 ms absolute deadline and separate 400 ms cancellation",
        "checks": checks,
        "slow_stream_complete_ms": slow["complete_ms"],
        "cancel_complete_ms": cancelled["complete_ms"],
        "passed": all(checks.values()),
    }
    (output_root / "requests.jsonl").write_text(
        json.dumps(slow, ensure_ascii=False) + "\n" + json.dumps(cancelled, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_json(output_root / "validation.json", result)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("output_root", type=Path)
    args = parser.parse_args()
    print(json.dumps(run_deadline_smoke(args.output_root), ensure_ascii=False, indent=2))
