"""Damaged photos made again by themselves. A finished photo that turns out broken (a JPG on Google Drive that
can't be read when its white-background copy is made, or a half-written JPG the Drive sync finds on the server)
is listed in <data>/repairs.json. When no other job is running, its model is recoloured again from its base photo
(fetched back from Drive's _bases when archived: no new AI photo, so no cost), the Drive sync uploads it over the
broken one (same name, so it is replaced), and its folder's white-background copies are made again (the ones
already there are skipped)."""

import json
import threading
import time
from pathlib import Path
from typing import List, Optional

from . import catalogue, studio
from .studio import DRIVE_LIST_LOCK

BROKEN = ("truncated", "cannot identify image", "broken data stream", "image file is", "unrecognized data stream")
UPLOAD_WAIT_S = 3 * 3600  # a remade photo not on Drive by then is given up (shown as failed)


def is_broken(error: str) -> bool:
    """An error that means the photo itself is damaged (not a network or permission problem)."""
    return any(w in str(error).lower() for w in BROKEN)


class Repairs:
    def __init__(self, app, data: Path, white_queue=None, wake_sync=None):
        self.app, self.file = app, Path(data) / "repairs.json"
        self.white_queue, self.wake_sync = white_queue, wake_sync
        self.lock = threading.Lock()

    # ---- the list on disk
    def load(self) -> dict:
        try:
            q = json.loads(self.file.read_text())
            return {"todo": list(q.get("todo", [])), "log": list(q.get("log", []))}
        except (OSError, ValueError):
            return {"todo": [], "log": []}

    def save(self, q: dict):
        self.file.parent.mkdir(parents=True, exist_ok=True)
        q["log"] = q["log"][-200:]
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(q, indent=1))
        tmp.replace(self.file)

    def status(self) -> dict:
        q = self.load()
        return {"waiting": [t for t in q["todo"] if t["state"] == "waiting"],
                "working": [t for t in q["todo"] if t["state"] != "waiting"],
                "done": [r for r in q["log"] if r.get("result") == "done"][-30:],
                "failed": [r for r in q["log"] if r.get("result") == "failed"][-30:]}

    def _add(self, item: dict) -> bool:
        with self.lock:
            q = self.load()
            same = (lambda r: r.get("drive") == item["drive"]) if item.get("drive") else \
                (lambda r: (r.get("batch"), r.get("rel")) == (item.get("batch"), item.get("rel")))
            if sum(1 for r in q["log"] if same(r)) >= 2:
                return False  # made again twice already and still broken: left for a person (see the log)
            if any(t.get("drive") == item.get("drive") and t.get("rel") == item.get("rel") for t in q["todo"]):
                return False
            q["todo"].append({**item, "state": "waiting", "added": round(time.time())})
            self.save(q)
            return True

    def add_drive(self, path: str, why: str = "") -> bool:
        """A catalogue photo on Drive, by its path under the photos folder (Pure Cotton/Girls/Navy/Co-ords/
        Full sleeve set/m0178_back.jpg)."""
        path = "/".join(p.strip() for p in str(path).split("/") if p.strip())
        return bool(path) and self._add({"drive": path, "why": str(why)[:200]})

    def add_local(self, root: Path, key: str, info: Optional[dict] = None, why: str = "half-written on the server") -> bool:
        """A broken JPG the Drive sync took off the server (key as in _drive.txt)."""
        drive = "/".join(list(info["parts"]) + [info["name"]]) if info else ""
        return self._add({"drive": drive, "batch": Path(root).name, "rel": key.split("#")[0], "why": str(why)[:200]})

    # ---- finding the photo's batch
    def _specs(self):
        for spec_file in sorted(Path(self.app.out).glob("*/spec.json")):
            try:
                yield studio.Spec(**json.loads(spec_file.read_text()))
            except Exception:
                continue

    def _resolve(self, item: dict) -> Optional[dict]:
        """batch, rel, model, pose of the item (batch and rel given for a local photo)."""
        if item.get("batch") and item.get("rel"):
            rel = item["rel"]
            try:
                model, pose = int(rel.split("/")[0][1:]), rel.rsplit("/", 1)[1].rsplit("_", 1)[0]
            except (ValueError, IndexError):
                return None
            return {"batch": item["batch"], "rel": rel, "model": model, "pose": pose}
        parts = item["drive"].split("/")
        for spec in self._specs():
            hit = catalogue.locate(spec, parts[:-1], parts[-1])
            if hit:
                return {"batch": spec.name, "rel": hit["rel"], "model": hit["model"], "pose": hit["pose"]}
        return None

    # ---- the work, every minute
    def tick(self):
        with self.lock:
            q = self.load()
            if not q["todo"]:
                return
            changed = False
            for item in [t for t in q["todo"] if t["state"] == "making"]:
                changed |= self._check_making(q, item)
            for item in [t for t in q["todo"] if t["state"] == "uploading"]:
                changed |= self._check_upload(q, item)
            waiting = [t for t in q["todo"] if t["state"] == "waiting"]
            if waiting and not any(t["state"] == "making" for t in q["todo"]):
                changed |= self._start(q, waiting)
            if changed:
                self.save(q)

    def _finish(self, q: dict, item: dict, result: str, note: str = ""):
        q["todo"] = [t for t in q["todo"] if t is not item]
        q["log"].append({**{k: v for k, v in item.items() if k not in ("specs", "state")},
                         "result": result, "note": note[:300], "time": round(time.time())})

    def _start(self, q: dict, waiting: List[dict]) -> bool:
        app = self.app
        if any(j.finished is None for j in app.jobs.values()):
            return False  # a batch is running: the repair waits for it
        found = []
        for it in waiting:  # a photo no batch here makes is dropped (shown as failed)
            w = self._resolve(it)
            if w is None:
                self._finish(q, it, "failed", "no batch on the server makes this photo")
            else:
                found.append((it, w))
        if not found:
            return True
        (item, where), waiting = found[0], found[1:]
        root = Path(app.out) / where["batch"]
        try:
            spec = json.loads((root / "spec.json").read_text())
            source = spec.get("base_from") or where["batch"]  # a twin's photos are made by its source batch
            src_root = Path(app.out) / source
            src = json.loads((src_root / "spec.json").read_text())
        except (OSError, ValueError) as exc:
            self._finish(q, item, "failed", f"batch: {exc}")
            return True
        # every photo of the same model waiting in the same source batch is made in the same run
        wheres = [(item, where)]
        for other, w in waiting:
            try:
                o_spec = json.loads((Path(app.out) / w["batch"] / "spec.json").read_text())
            except (OSError, ValueError):
                continue
            if (o_spec.get("base_from") or w["batch"]) == source and w["model"] == where["model"]:
                wheres.append((other, w))
        for it, w in wheres:
            self._forget(Path(app.out) / w["batch"], w["rel"], w["pose"])
            it.update(batch=w["batch"], rel=w["rel"], model=w["model"])
        # the job's own spec.json is written over (one model): the batches' own are put back afterwards
        names = [source] + [studio.fabric_twin(studio.Spec(**src), f).name for f in src.get("also_fabrics", [])]
        specs = {}
        for n in names:
            f = Path(app.out) / n / "spec.json"
            if f.exists():
                specs[n] = f.read_text()
        body = {**src, "first_model": where["model"], "models": 1}
        try:
            job = self._run_job(studio.Spec(**body))
        except Exception as exc:
            self._put_back(specs)
            for it, _ in wheres:
                it["note"] = f"couldn't start: {exc}"[:300]
            return True
        for it, _ in wheres:
            it.update(state="making", job=job.id, specs=specs, started=round(time.time()))
        return True

    def _run_job(self, spec: "studio.Spec"):
        from .server import Job

        app = self.app
        restore = app.cloud.restore_base if getattr(app, "cloud", None) else None
        with app.lock:
            if any(j.finished is None for j in app.jobs.values()):
                raise RuntimeError("a batch started meanwhile")
            job = Job([spec], app.out, app.engine, app.workers, "recolor", restore=restore)
            job.label = "repair"
            app.jobs[job.id] = job
        job.thread.start()
        return job

    @staticmethod
    def _forget(root: Path, rel: str, pose: str):
        """The photo is taken as never made: its upload notes go, and so do its files on the server."""
        with DRIVE_LIST_LOCK:
            for name in ("_drive.txt", "_freed.txt"):
                f = root / name
                if f.exists():
                    lines = f.read_text().splitlines()
                    keep = [x for x in lines if x != rel and not x.startswith(rel + "#")]
                    if len(keep) != len(lines):
                        f.write_text("".join(f"{x}\n" for x in keep))
        (root / rel).unlink(missing_ok=True)
        (root / rel).with_name(f"{pose}.png").unlink(missing_ok=True)

    def _put_back(self, specs: dict):
        for n, text in (specs or {}).items():
            f = Path(self.app.out) / n / "spec.json"
            try:
                f.write_text(text)
            except OSError:
                pass

    def _check_making(self, q: dict, item: dict) -> bool:
        job = self.app.jobs.get(item.get("job"))
        if job is None:  # the server restarted meanwhile: made again from the start
            self._put_back(item.pop("specs", None))
            item.update(state="waiting", job=None)
            return True
        if job.finished is None:
            return False
        self._put_back(item.pop("specs", None))
        root = Path(self.app.out) / item["batch"]
        if (root / item["rel"]).exists() or self._on_drive(root, item["rel"]):
            item.update(state="uploading", made=round(time.time()))
            if self.wake_sync:
                self.wake_sync()
        else:
            self._finish(q, item, "failed", job.error or "not made again (its base photo is missing?)")
        return True

    @staticmethod
    def _on_drive(root: Path, rel: str) -> bool:
        f = root / "_drive.txt"
        with DRIVE_LIST_LOCK:
            lines = f.read_text().splitlines() if f.exists() else []
        return any(x == rel or x.startswith(rel + "#") for x in lines)

    def _check_upload(self, q: dict, item: dict) -> bool:
        root = Path(self.app.out) / item["batch"]
        if self._on_drive(root, item["rel"]):
            folder = "/".join(item["drive"].split("/")[:-1]) if item.get("drive") else ""
            if folder and self.white_queue is not None:
                try:
                    self.white_queue.add(folder)
                except Exception:
                    pass
            self._finish(q, item, "done", "made again and uploaded" + (f"; white copy: {folder}" if folder else ""))
            return True
        if time.time() - item.get("made", time.time()) > UPLOAD_WAIT_S:
            self._finish(q, item, "failed", "made again but not uploaded to Drive in time (did it fail its check?)")
            return True
        return False

    def run_forever(self, every: float = 60):
        while True:
            try:
                self.tick()
            except Exception:
                pass
            time.sleep(every)
