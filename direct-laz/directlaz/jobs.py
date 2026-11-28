"""Progress log + state file for one long-running command. The log always ends with an explicit DONE or FAILED line."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .config import utcnow


def pid_alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


class Job:
    def __init__(self, logs_dir, kind: str, label: str = ""):
        self.dir = Path(logs_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.name = f"{kind}-{time.strftime('%Y%m%dT%H%M%S')}"
        self.log_path = self.dir / f"{self.name}.log"
        self.state_path = self.dir / f"{self.name}.json"
        self.state = {"job": self.name, "kind": kind, "label": label, "state": "running", "pid": os.getpid(), "started": utcnow(),
                      "finished": None, "error": None}
        self._write()

    @classmethod
    def attach(cls, logs_dir, name: str) -> "Job":
        j = cls.__new__(cls)
        j.dir = Path(logs_dir)
        j.name, j.log_path, j.state_path = name, j.dir / f"{name}.log", j.dir / f"{name}.json"
        j.state = json.loads(j.state_path.read_text())
        j.state["pid"] = os.getpid()
        j._write()
        return j

    def _write(self) -> None:
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.state, indent=2))
        os.replace(tmp, self.state_path)

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a") as fh:
            fh.write(line + "\n")

    def done(self) -> None:
        self.log("DONE")
        self.state.update(state="done", finished=utcnow())
        self._write()

    def fail(self, err: str) -> None:
        self.log(f"FAILED: {err}")
        self.state.update(state="failed", finished=utcnow(), error=err)
        self._write()


def list_jobs(logs_dir, limit: int = 20) -> list[dict]:
    out = []
    for p in Path(logs_dir).glob("*.json"):
        try:
            st = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if st.get("state") == "running" and not pid_alive(st.get("pid")):
            st["state"] = "stale"
        out.append(st)
    out.sort(key=lambda s: (s.get("started") or "", s.get("job") or ""), reverse=True)
    return out[:limit]
