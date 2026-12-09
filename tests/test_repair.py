import json
import threading
from pathlib import Path
from types import SimpleNamespace

from jagimage import catalogue, studio
from jagimage.repair import Repairs, is_broken
from jagimage.whitejob import WhiteQueue


def girls_spec(**kw):
    return studio.Spec(**{"category": "Kids_Girls", "top": "FullSleeveTee", "bottom": "Trackpants", "fabric": "PureCotton",
                          "top_colours": ["Navy", "White"], "pairing": "match", "models": 2, "first_model": 178,
                          "drive_layout": "catalogue", "free_after_upload": True, "poses": ["front_main", "back"], **kw})


def test_locate_is_files_the_other_way_round(tmp_path):
    spec = girls_spec()
    b = studio.Batch(spec, out=str(tmp_path))
    for t, bottom in spec.pairs():
        for pose in spec.poses:
            jpg = b.out_path(178, t, bottom, pose).with_name(f"{pose}_2000x2000.jpg")
            jpg.parent.mkdir(parents=True, exist_ok=True)
            jpg.write_bytes(b"x")
    rows = [f for f in catalogue.files(b)]
    assert rows
    for f in rows:
        hit = catalogue.locate(spec, f["parts"], f["name"])
        assert hit is not None, f["parts"]
        assert hit["rel"] == f["rel"] and hit["keys"] == [f["key"]]
    assert catalogue.locate(spec, ["Pure Cotton", "Girls", "Navy", "Co-ords", "Full sleeve set"], "m0178_back.jpg")["rel"] \
        == "m0178/Navy__Navy/back_2000x2000.jpg"
    assert catalogue.locate(spec, ["Cotton Mix", "Girls", "Navy", "Co-ords", "Full sleeve set"], "m0178_back.jpg") is None
    assert catalogue.locate(spec, ["Pure Cotton", "Girls", "Navy", "Co-ords", "Hoodies set"], "m0178_back.jpg") is None
    assert catalogue.locate(spec, ["Pure Cotton", "Girls", "Pink", "Co-ords", "Full sleeve set"], "m0178_back.jpg") is None


def test_broken_means_the_file_not_the_network():
    assert is_broken("image file is truncated (18 bytes not processed)")
    assert is_broken(OSError("cannot identify image file <_io.BytesIO>"))
    assert not is_broken("HTTP Error 401: Unauthorized")


class FakeJob:
    def __init__(self, make):
        self.id, self.finished, self.error = "j1", None, None
        self.make = make


def fake_app(tmp_path):
    out = tmp_path / "studio"
    spec = girls_spec()
    root = out / spec.name
    root.mkdir(parents=True)
    (root / "spec.json").write_text(json.dumps(studio.asdict(spec), indent=2))
    return SimpleNamespace(out=str(out), jobs={}, lock=threading.Lock(), engine=None, workers=1, cloud=None), spec


def test_a_damaged_photo_is_made_again_uploaded_and_white_copied(tmp_path, monkeypatch):
    app, spec = fake_app(tmp_path)
    root = Path(app.out) / spec.name
    rel = "m0178/Navy__Navy/back_2000x2000.jpg"
    (root / "_drive.txt").write_text(f"{rel}#set\nm0178/Navy__Navy/front_main_2000x2000.jpg#set\n")
    (root / "_freed.txt").write_text(f"{rel}\n")
    spec_text = (root / "spec.json").read_text()
    white = []
    rep = Repairs(app, tmp_path / "data", white_queue=SimpleNamespace(add=white.append), wake_sync=lambda: None)
    started = []

    def run_job(sp):
        assert sp.first_model == 178 and sp.models == 1
        (root / "spec.json").write_text(json.dumps({"overwritten": True}))  # as a real job does
        job = FakeJob(None)
        app.jobs[job.id] = job
        started.append(job)
        return job
    monkeypatch.setattr(rep, "_run_job", run_job)

    assert rep.add_drive("Pure Cotton/Girls/Navy/Co-ords/Full sleeve set/m0178_back.jpg", "truncated")
    assert not rep.add_drive("Pure Cotton/Girls/Navy/Co-ords/Full sleeve set/m0178_back.jpg")  # once in the list
    app.jobs["other"] = SimpleNamespace(finished=None)  # a batch is running: the repair waits
    rep.tick()
    assert not started
    del app.jobs["other"]
    rep.tick()
    assert len(started) == 1
    # its upload notes are gone (so the Drive sync sends it again), the other photo's stay
    assert (root / "_drive.txt").read_text() == "m0178/Navy__Navy/front_main_2000x2000.jpg#set\n"
    assert (root / "_freed.txt").read_text() == ""
    assert rep.status()["working"][0]["state"] == "making"
    # the job makes the JPG and ends
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_bytes(b"jpg")
    started[0].finished = 1
    rep.tick()
    assert (root / "spec.json").read_text() == spec_text  # the batch's own spec is back
    assert rep.status()["working"][0]["state"] == "uploading"
    rep.tick()
    assert not white
    with open(root / "_drive.txt", "a") as f:
        f.write(f"{rel}#set\n")
    rep.tick()
    st = rep.status()
    assert not st["working"] and st["done"][0]["drive"].endswith("m0178_back.jpg")
    assert white == ["Pure Cotton/Girls/Navy/Co-ords/Full sleeve set"]


def test_a_repair_after_a_restart_starts_again_and_unknown_photos_fail(tmp_path, monkeypatch):
    app, spec = fake_app(tmp_path)
    rep = Repairs(app, tmp_path / "data")
    jobs = []
    monkeypatch.setattr(rep, "_run_job", lambda sp: jobs.append(FakeJob(None)) or app.jobs.setdefault("j1", jobs[-1]))
    rep.add_drive("Pure Cotton/Girls/Navy/Co-ords/Full sleeve set/m0179_front.jpg")
    rep.add_drive("Pure Cotton/Girls/Navy/Co-ords/Full sleeve set/m0179_back.jpg")  # same model: same run
    rep.add_drive("Pure Cotton/Boys/Navy/Co-ords/Full sleeve set/m0001_back.jpg")  # no such batch here
    rep.tick()
    assert len(jobs) == 1 and len(rep.status()["working"]) == 2
    app.jobs.clear()  # the server restarted
    rep.tick()  # back to waiting, and started again
    assert len(jobs) == 2
    assert any("no batch" in r["note"] for r in rep.status()["failed"])


def test_the_drive_sync_hands_over_a_half_written_photo(tmp_path):
    app, spec = fake_app(tmp_path)
    rep = Repairs(app, tmp_path / "data")
    root = Path(app.out) / spec.name
    info = {"parts": ["Pure Cotton", "Girls", "Navy", "Co-ords", "Full sleeve set"], "name": "m0178_back.jpg"}
    assert rep.add_local(root, "m0178/Navy__Navy/back_2000x2000.jpg#set", info)
    item = rep.status()["waiting"][0]
    assert item["rel"] == "m0178/Navy__Navy/back_2000x2000.jpg" and item["batch"] == spec.name
    assert item["drive"] == "Pure Cotton/Girls/Navy/Co-ords/Full sleeve set/m0178_back.jpg"


def test_white_queue_add_appends_while_a_job_runs(tmp_path):
    jobs = {"x": SimpleNamespace(finished=None)}
    q = WhiteQueue(drive=None, data=tmp_path, jobs=jobs)
    q.add("Cotton Mix/Girls")
    q.add("Pure Cotton/Girls/Navy/Co-ords/Full sleeve set")
    q.add("Cotton Mix/Girls")
    assert q.paths() == ["Cotton Mix/Girls", "Pure Cotton/Girls/Navy/Co-ords/Full sleeve set"]


def test_a_photo_whose_qc_record_was_lost_is_handed_to_the_repairs(tmp_path):
    import os
    import time

    from PIL import Image

    from jagimage.cloud import ORPHAN_AGE, DriveSync

    spec = girls_spec(qc_agent=True)
    root = tmp_path / spec.name
    root.mkdir()
    (root / "spec.json").write_text(json.dumps(studio.asdict(spec)))
    pair = root / "m0178" / "Navy__Navy"
    pair.mkdir(parents=True)
    for pose in ("front_main", "back"):
        Image.new("RGB", (20, 20)).save(pair / f"{pose}_2000x2000.jpg")
    (pair / "qc.json").write_text(json.dumps({"front_main": {"check": {"passed": True}}}))  # the back's record is lost
    got = []
    sync = DriveSync(SimpleNamespace(connected=True), lambda: str(tmp_path))
    sync.on_broken = lambda root, key, info, why: got.append((key, why))
    sync.pending()
    assert not sync.orphans  # just made: its record may still be on its way
    old = time.time() - ORPHAN_AGE - 10
    os.utime(pair / "back_2000x2000.jpg", (old, old))
    rows = sync.pending()
    assert [k for _, k, _ in sync.orphans] == ["m0178/Navy__Navy/back_2000x2000.jpg#set"]
    assert all("back" not in k for _, k, _, _ in rows)  # never sent unchecked


def test_the_job_queue_lets_waiting_repairs_go_first(tmp_path):
    from jagimage.server import JobQueue

    started = []
    app = SimpleNamespace(jobs={}, start=lambda body: started.append(body) or SimpleNamespace(id="x", finished=None),
                          repairs=SimpleNamespace(status=lambda: {"waiting": [{"drive": "a"}]}))
    q = JobQueue(app, tmp_path / "q.json")
    q.set([{"category": "Kids_Boys"}])
    q.tick()
    assert not started and "repairs" in q.note
    app.repairs = SimpleNamespace(status=lambda: {"waiting": []})
    q.tick()
    assert started


def test_finished_pairs_small_files_are_folded_into_one(tmp_path):
    from PIL import Image

    from jagimage.cloud import DriveSync

    root = tmp_path / "B"
    done = root / "m0001" / "Red__Red"
    done.mkdir(parents=True)
    (done / "qc.json").write_text(json.dumps({"front_main": {"check": {"passed": True}}}))
    Image.new("RGB", (8, 8)).save(done / "front_main_qc.jpg")
    busy = root / "m0001" / "Navy__Navy"
    busy.mkdir()
    (busy / "qc.json").write_text("{}")
    Image.new("RGB", (8, 8)).save(busy / "front_main_2000x2000.jpg")  # still to send: kept
    base = root / "m0001" / "_base" / "dark-dark"
    base.mkdir(parents=True)
    (base / "front_main.png.archived").write_text("{}")
    (base / "front_main_base_qc.json").write_text(json.dumps({"ok": True}))
    (base / "back.png").write_bytes(b"x")  # not archived: its check stays
    (base / "back_base_qc.json").write_text("{}")
    assert DriveSync.compact(root) == 4
    assert not done.exists() and (busy / "qc.json").exists() and (base / "back_base_qc.json").exists()
    assert not (base / "front_main_base_qc.json").exists() and (base / "front_main.png.archived").exists()
    rows = [json.loads(x) for x in (root / "_qc_archive.jsonl").read_text().splitlines()]
    assert {"dir": "m0001/Red__Red", "qc": {"front_main": {"check": {"passed": True}}}} in rows
    assert {"base": "m0001/_base/dark-dark/front_main_base_qc.json", "qc": {"ok": True}} in rows
    assert DriveSync.compact(root) == 0


def test_a_billing_hard_limit_pauses_the_job_queue(tmp_path):
    from jagimage import studio
    from jagimage.server import JobQueue

    assert studio.account_problem(RuntimeError("BadRequestError: Error code: 400 - Billing hard limit has been reached"), "openai")
    job = SimpleNamespace(id="j", finished=1, error="BadRequestError: Error code: 400 - Billing hard limit has been reached",
                          batches=[SimpleNamespace(fatal=None)], stopped=False)
    app = SimpleNamespace(jobs={"j": job}, start=lambda body: None, repairs=None)
    q = JobQueue(app, tmp_path / "q.json")
    q.set([{"provider": "openai"}, {"provider": "openai"}])
    q.current = "j"
    q.tick()
    assert q.paused and "credits" in q.note and q.load()["bodies"] == [{"provider": "openai"}, {"provider": "openai"}]


def test_a_copy_job_copies_only_the_chosen_models_and_skips_copies_already_there(tmp_path):
    import time

    from jagimage import copyjob

    class FakeDrive:
        def __init__(self):
            self.trees = {"Pure Cotton/Girls": [
                {"id": "a", "name": "m0072_front.jpg", "path": ["Red", "Co-ords", "Full sleeve set"]},
                {"id": "b", "name": "m0251_back.jpg", "path": ["Red", "Full sleeve"]},
                {"id": "c", "name": "m0252_front.jpg", "path": ["Red", "Full sleeve"]},  # a later model: not copied
                {"id": "d", "name": "m0071_front.jpg", "path": ["Navy", "Full sleeve"]}],
                "First 180/Pure Cotton/Girls": [{"id": "x", "name": "m0251_back.jpg", "path": ["Red", "Full sleeve"]}]}
            self.copies = []

        def folder_id(self, parts):
            return "/".join(parts)

        def list_tree(self, folder, depth=7, limit=0):
            return self.trees.get(folder, [])

        def copy(self, file_id, parts, name):
            self.copies.append(("/".join(parts), name, file_id))

    drive, jobs = FakeDrive(), {}
    job = copyjob.start(drive, tmp_path, jobs, [{"path": "Pure Cotton/Girls", "from": 72, "to": 251}], "First 180")
    assert (tmp_path / "copy_job.json").exists()
    job.thread.join(5)
    assert drive.copies == [("First 180/Pure Cotton/Girls/Red/Co-ords/Full sleeve set", "m0072_front.jpg", "a")]
    assert job.counts == {"photos": 2, "copied": 1, "skipped": 1, "errors": 0} and job.stage == "done"
    assert not (tmp_path / "copy_job.json").exists()
