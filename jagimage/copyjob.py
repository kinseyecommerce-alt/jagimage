"""Copies of some models' photos into a folder of their own on Google Drive, e.g. the first 180 kids models of
each category into "First 180/", keeping every folder below as it is ("First 180/Pure Cotton/Girls/Red/Co-ords/
Full sleeve set/m0072_front.jpg"). Drive makes the copies itself (nothing is downloaded); a copy already there is
skipped, and the job is kept on disk so it goes on after a server restart."""

import json
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List

MODEL = re.compile(r"^m(\d{4})_")
WORKERS = 6


class CopyJob:
    def __init__(self, drive, data: Path, sources: List[dict], to: str, workers: int = WORKERS):
        """sources: [{"path": "Pure Cotton/Girls", "from": 72, "to": 251}]: the photos of those models under that
        folder of the photos folder; to: the folder (in the photos folder) the copies go to."""
        self.id = uuid.uuid4().hex[:8]
        self.drive, self.data, self.workers = drive, Path(data), max(1, int(workers))
        self.sources = [{"path": "/".join(p for p in str(s["path"]).split("/") if p.strip()),
                         "from": int(s["from"]), "to": int(s["to"])} for s in sources]
        self.dest = [p for p in str(to).split("/") if p.strip()]
        if not self.sources or not self.dest:
            raise ValueError("Give the folders to copy from and the folder to copy to")
        self.counts = {"photos": 0, "copied": 0, "skipped": 0, "errors": 0}
        self.stage, self.error, self.log = "starting", None, []
        self.started, self.finished = time.time(), None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name=f"copy-{self.id}")

    def status(self) -> dict:
        return {"id": self.id, "sources": self.sources, "to": "/".join(self.dest), "stage": self.stage,
                "counts": dict(self.counts), "error": self.error, "running": self.finished is None,
                "elapsed": round((self.finished or time.time()) - self.started), "log": self.log[-20:]}

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        try:
            for src in self.sources:
                if self.stop.is_set():
                    break
                self._one(src)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"[:300]
        finally:
            self.finished = time.time()
            self.stage = "stopped" if self.stop.is_set() else ("failed" if self.error else "done")
            if self.stage == "done":
                (self.data / "copy_job.json").unlink(missing_ok=True)

    def _one(self, src: dict):
        parts = src["path"].split("/")
        self.stage = f"reading {src['path']}"
        files = [f for f in self.drive.list_tree(self.drive.folder_id(parts), depth=7, limit=1000000)
                 if (m := MODEL.match(f["name"])) and src["from"] <= int(m[1]) <= src["to"]]
        self.counts["photos"] += len(files)
        try:  # what is already copied (a job started again)
            have = {("/".join(f["path"]), f["name"]) for f in self.drive.list_tree(
                self.drive.folder_id(self.dest + parts), depth=7, limit=1000000)}
        except Exception:
            have = set()
        todo = [f for f in files if ("/".join(f["path"]), f["name"]) not in have]
        self.counts["skipped"] += len(files) - len(todo)
        lock = threading.Lock()

        def copy(f):
            if self.stop.is_set():
                return
            self.stage = "/".join(parts + list(f["path"]))
            for attempt in range(3):
                try:
                    self.drive.copy(f["id"], self.dest + parts + list(f["path"]), f["name"])
                    with lock:
                        self.counts["copied"] += 1
                    return
                except Exception as exc:
                    if attempt == 2:
                        with lock:
                            self.counts["errors"] += 1
                            self.log.append({"file": "/".join(parts + list(f["path"]) + [f["name"]]), "error": str(exc)[:200]})
                            del self.log[:-200]
                    else:
                        time.sleep(5 * (attempt + 1))  # Drive's rate limit: a little later

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            list(pool.map(copy, todo))


def start(drive, data: Path, jobs: dict, sources: List[dict], to: str) -> CopyJob:
    if any(j.finished is None for j in jobs.values()):
        raise ValueError("A copy job is already going: wait for it or stop it")
    job = CopyJob(drive, data, sources, to)
    Path(data).mkdir(parents=True, exist_ok=True)
    (Path(data) / "copy_job.json").write_text(json.dumps({"sources": job.sources, "to": "/".join(job.dest)}))
    jobs[job.id] = job.start()
    return job


def resume(drive, data: Path, jobs: dict):
    """After a restart: the unfinished copy job goes on (copies already made are skipped)."""
    f = Path(data) / "copy_job.json"
    if f.exists():
        spec = json.loads(f.read_text())
        return start(drive, data, jobs, spec["sources"], spec["to"])
