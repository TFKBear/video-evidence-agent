"""Real local Redis + subprocess CLI + deterministic HTTP, never calls a paid API."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

from mock_deepseek_server import Handler

ROOT = Path(__file__).resolve().parents[1]


class DemoHandler(Handler):
    mode = "happy"
    fail_once = False
    stall_once = False
    stalled = threading.Event()
    release = threading.Event()
    calls = 0

    def do_POST(self):
        cls = type(self)
        cls.calls += 1
        if cls.fail_once:
            cls.fail_once = False
            self.send_error(503)
            return
        if cls.stall_once:
            cls.stall_once = False
            cls.stalled.set()
            cls.release.wait(60)
            return
        super().do_POST()


def main():
    root = ROOT / "outputs" / "queue-demo" / uuid4().hex
    server = ThreadingHTTPServer(("127.0.0.1", 0), DemoHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONUTF8="1",
               DEEPSEEK_API_KEY="local-mock-only", NO_PROXY="127.0.0.1,localhost",
               DEEPSEEK_BASE_URL=f"http://127.0.0.1:{server.server_port}",
               VIDEO_REDIS_URL="redis://127.0.0.1:16389/14", VIDEO_QUEUE_DIR=str(root))
    cli = [sys.executable, "-m", "video_agent"]
    submit = ["submit", "--input", "data/demo_binary_search.json"]
    once = ["worker", "--once"]

    def call(*args):
        proc = subprocess.run([*cli, *args], cwd=ROOT, env=env, capture_output=True,
                              encoding="utf-8", timeout=50, check=False)
        if proc.returncode:
            raise RuntimeError(proc.stderr or proc.stdout)
        item = json.loads(proc.stdout)
        print(args[0], item.get("job_id", "")[:12], item["status"],
              "attempts", item.get("attempts"), "duplicate", item.get("duplicate"), flush=True)
        return item

    def require(ok, message):
        if not ok:
            raise RuntimeError(message)

    try:
        print("Local Redis / scripted HTTP. Artifacts:", root, flush=True)
        first = call(*submit)
        job = first["job_id"]
        again = call(*submit)
        require(again["duplicate"] and again["job_id"] == job, "duplicate submitted")
        DemoHandler.fail_once = True
        require(call(*once)["status"] == "retrying", "503 not scheduled")
        time.sleep(2.1)
        result = call(*once)
        require(result["status"] == "completed" and result["attempts"] == 2, "retry failed")
        require(Path(result["report"]).exists(), "missing report")
        require(call(*submit)["status"] == "completed", "terminal job replayed")
        require(call(*once)["status"] == "idle", "duplicate consumed")
        require(DemoHandler.calls == 3, "unexpected model calls")
        print("PASS duplicate + 503 + retry + result reuse; HTTP requests:", DemoHandler.calls)

        DemoHandler.mode = "exhausted"
        review = call(*submit, "--max-rounds", "1")["job_id"]
        require(call(*once)["status"] == "pending_review", "missing interrupt")
        before = DemoHandler.calls
        decision = call("decide", review, "--decision", "reject", "--note", "invalid quote")
        require(decision["status"] == "rejected" and DemoHandler.calls == before, "review replay")
        print("PASS review in a separate process, extra HTTP requests:", DemoHandler.calls - before)

        DemoHandler.mode = "happy"
        DemoHandler.stall_once = True
        crash = call(*submit, "--top-k", "4")["job_id"]
        worker = subprocess.Popen([*cli, *once], cwd=ROOT, env=env)
        try:
            require(DemoHandler.stalled.wait(35), "worker did not reach mock")
            require(call("status", crash)["status"] == "running", "worker was not running")
            # Only terminate our own intentionally blocked test worker.
        finally:
            if worker.poll() is None:
                worker.kill()
            worker.wait(timeout=10)
            DemoHandler.release.set()
        time.sleep(10.2)
        recovered = call(*once)
        require(recovered["job_id"] == crash and recovered["attempts"] == 2
                and recovered["status"] == "completed", "no takeover")
        print("PASS killed worker recovered by a new process; reports:", root)
    finally:
        DemoHandler.release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


if __name__ == "__main__":
    main()
