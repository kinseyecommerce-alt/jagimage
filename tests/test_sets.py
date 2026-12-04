import io
from pathlib import Path

import pytest
from PIL import Image

from jagimage import library as L
from jagimage import sheets, studio
from test_studio import fake_generate

WOMEN = {"Black": "#000000", "Blue": "#006CD1", "Maroon": "#3D0202", "White": "#FFFFFF", "Red": "#CF1D1D",
         "Yellow": "#FFAB19", "Light Pink": "#F6ADD2", "Dark Pink": "#E43F8C"}
MEN = {"Black": "#000000", "Blue": "#006CD1", "Green": "#132E13", "Maroon": "#3D0202", "Melange": "#DADDDA",
       "White": "#FFFFFF", "Red": "#CF1D1D", "Yellow": "#FFAB19"}


@pytest.fixture
def shop_colours():
    before = {f: {c: dict(v) for c, v in cats.items()} for f, cats in L.CATEGORY_COLOURS.items()}
    L.set_colours("CottonMix", WOMEN, ["Women", "Kids_Girls"])
    L.set_colours("CottonMix", MEN, ["Men", "Kids_Boys"])
    yield
    for f, cats in before.items():
        for c, cols in cats.items():
            L.set_colours(f, cols, [c])


def sheet(rows_by_sheet) -> bytes:
    import openpyxl

    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for name, rows in rows_by_sheet.items():
        ws = wb.create_sheet(name)
        ws.append(["S.NO", "CATEGORY", "STYLE", "TOP COLOR", "BOTTOM COLOR", "MODEL IMAGES SET REQUIRED QTY"])
        for i, r in enumerate(rows, 1):
            ws.append([i, *r])
        ws.append([None, None, None, None, "TOTAL", sum(r[-1] for r in rows)])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def test_a_sets_sheet_becomes_coord_and_combo_batches(shop_colours):
    data = sheet({
        "SETS": [("BOYS", "SET-HOOD-TRACK PANT", "BLACK", "GREY", 60), ("BOYS", "SET-HOOD-TRACK PANT", "GREY", "BLACK", 45),
                 ("BOYS", "SET-HOOD-TRACK PANT", "WHITE", "BLACK", 60), ("BOYS", "SET-HALF SLEEVE-SHORTS", "R.BLUE", "GREY", 30)],
        "COORDS": [("GIRLS", "COORD-FULL SLEEVE-PANT", "D.PINK", "D.PINK", 60), ("GIRLS", "COORD-FULL SLEEVE-PANT", "L.PINK", "L.PINK", 45),
                   ("GIRLS", "COORD-HALF SLEEVE-SHORTS", "WHITE", "WHITE", 40), ("GIRLS", "COORD-HOOD-TRACK PANT", "M.GREEN", "M.GREEN", 10)],
    })
    bodies, problems = sheets.read_plan(data, "CottonMix")
    by = {(b["category"], b["top"], b["set_type"]): b for b in bodies}
    hood = by[("Kids_Boys", "Hoodie", "combo")]
    assert hood["bottom"] == "Trackpants" and hood["models"] == 60 and hood["shot"] == "outfit"
    assert hood["colour_pairs"] == [["Black", "Melange", 60], ["Melange", "Black", 45], ["White", "Black", 60]]
    assert by[("Kids_Boys", "HalfSleeveTee", "combo")]["colour_pairs"] == [["Blue", "Melange", 30]]
    full = by[("Kids_Girls", "FullSleeveTee", "coord")]
    assert full["colour_pairs"] == [["Dark Pink", "Dark Pink", 60], ["Light Pink", "Light Pink", 45]] and full["models"] == 60
    # a white coord gets a black bottom (bottoms aren't made in white)
    assert by[("Kids_Girls", "HalfSleeveTee", "coord")]["colour_pairs"] == [["White", "Black", 40]]
    assert any("COORDS row 4" in p and "Black bottom" in p for p in problems)
    # Green isn't one of the girls' Cotton Mix colours
    assert any("COORDS row 5" in p and "M.GREEN" in p for p in problems)
    assert ("Kids_Girls", "Hoodie", "coord") not in by
    for b in bodies:  # every batch is a valid Studio batch
        sp = studio.Spec(**{**b, "provider": "openai"})
        assert sp.name.endswith("_Coord" if b["set_type"] == "coord" else "_Combo")


def test_colour_pairs_go_only_on_their_models(tmp_path, shop_colours):
    sp = studio.Spec(category="Kids_Boys", top="Hoodie", bottom="Trackpants", fabric="CottonMix", models=3, set_type="combo",
                     colour_pairs=[["Black", "Melange", 3], ["Melange", "Black", 1]], poses=["front_main"])
    assert sp.pairs(1) == [("Black", "Melange"), ("Melange", "Black")] and sp.pairs(3) == [("Black", "Melange")]
    assert sp.bases(1) == [("dark", "light"), ("light", "dark")] and sp.bases(2) == [("dark", "light")]
    p = sp.plan()
    assert p["ai_images"] == 4 and p["recoloured_images"] == 4   # model 1: two shoots; models 2-3: one
    with pytest.raises(ValueError, match="aren't made in white"):
        studio.Spec(category="Kids_Boys", top="Hoodie", bottom="Trackpants", fabric="CottonMix", colour_pairs=[["Black", "White"]])
    with pytest.raises(ValueError, match="between 1 and 2"):
        studio.Spec(category="Kids_Boys", top="Hoodie", bottom="Trackpants", fabric="CottonMix", models=2, colour_pairs=[["Black", "Melange", 5]])
    counts = studio.Batch(sp, out=tmp_path, generate=fake_generate, workers=1).run()
    assert counts["ai_done"] == 4 and counts["recoloured"] == 4 and counts["errors"] == 0
    made = sorted(str(f.relative_to(tmp_path / sp.name)) for f in (tmp_path / sp.name).glob("m*/*/front_main_*.jpg"))
    assert made == ["m0001/Black__Melange/front_main_2000x2000.jpg", "m0001/Melange__Black/front_main_2000x2000.jpg",
                    "m0002/Black__Melange/front_main_2000x2000.jpg", "m0003/Black__Melange/front_main_2000x2000.jpg"]


def test_the_shops_real_plan_reads_whole(shop_colours):
    plan = Path("/root/.claude/uploads/073f8049-dff8-5d97-9ec3-1cbe28eadb51/23aaac49-KKI_sets_plan.xlsx")
    if not plan.exists():
        pytest.skip("the shop's sheet isn't on this machine")
    bodies, problems = sheets.read_plan(plan.read_bytes(), "CottonMix")
    sets = sum(n for b in bodies for _, _, n in b["colour_pairs"])
    assert len(bodies) == 15 and sets == 2250 + 3905
    assert all("Black bottom" in p for p in problems) and len(problems) == 3  # the three white coords


def test_sets_plan_upload_prices_and_runs_on_the_website(tmp_path, shop_colours, monkeypatch):
    import base64
    import json
    import threading
    import time

    from jagimage.cloud import Agent, Cloud, Drive
    from jagimage.server import serve
    from test_cloud import PASSWORD, call

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    cloud = Cloud(tmp_path / "data", lambda: str(tmp_path / "out"), password=PASSWORD, drive=Drive("", "", tmp_path / "data"),
                  agent=Agent(client=None, model="gemini-test"))
    app, httpd = serve(port=0, out=str(tmp_path / "out"), engine=lambda spec: fake_generate, cloud=cloud)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    cookie = call(base + "/login", {"password": PASSWORD})[1]["Set-Cookie"].split(";")[0]
    data = sheet({"SETS": [("BOYS", "SET-HOOD-TRACK PANT", "BLACK", "GREY", 2), ("BOYS", "SET-HOOD-TRACK PANT", "RED", "BLACK", 1)],
                  "COORDS": [("GIRLS", "COORD-HALF SLEEVE-SHORTS", "WHITE", "WHITE", 1)]})
    try:
        code, _, body = call(base + "/api/sets", {"filename": "plan.xlsx", "data": base64.b64encode(data).decode(),
                                                  "fabric": "CottonMix", "provider": "openai", "quality": "medium"}, cookie=cookie)
        plan = json.loads(body)
        assert code == 200, plan
        assert [(b["category"], b["set_type"], b["pairs"]) for b in plan["batches"]] == [
            ("Kids_Boys", "combo", ["Black/Melange ×2", "Red/Black ×1"]), ("Kids_Girls", "coord", ["White/Black ×1"])]
        assert plan["total"]["photos"] == (2 + 1 + 1) * 2 and plan["total"]["cost_inr"] > 0 and len(plan["problems"]) == 1
        assert call(base + "/api/sets", {"data": base64.b64encode(b"not excel").decode(), "provider": "openai"}, cookie=cookie)[0] == 400
        assert call(base + "/api/agent/start", {"plan_id": plan["plan_id"]}, cookie=cookie)[0] == 200
        for _ in range(900):
            runs = json.loads(call(base + "/api/agent/runs", cookie=cookie)[2])["runs"]
            if not runs[0]["running"]:
                break
            time.sleep(0.1)
        assert runs[0]["done"] == 2 and not runs[0]["error"], runs
        out = tmp_path / "out"
        assert len(list(out.glob("Kids_Boys_Hoodie_Trackpants_CottonMix_Combo/m*/*/front_main_*.jpg"))) == 3
        assert list(out.glob("Kids_Girls_HalfSleeveTee_Shorts_CottonMix_Coord/m*/White__Black/back_*.jpg"))
    finally:
        httpd.shutdown()


def test_finished_photos_go_to_drive_in_catalogue_folders_and_leave_the_server(tmp_path, shop_colours):
    from jagimage.cloud import DriveSync

    class FakeDrive:
        connected = True

        def __init__(self):
            self.files = {}

        def upload(self, local, parts, name):
            self.files["/".join(parts + [name])] = Image.open(local).size

    sp = studio.Spec(category="Kids_Boys", top="HalfSleeveTee", bottom="Shorts", fabric="CottonMix", models=1,
                     colour_pairs=[["Red", "Red"], ["Red", "Black"], ["White", "Black"]], poses=["front_main", "back"],
                     one_base=True, keep_png=False, drive_layout="catalogue", free_after_upload=True)
    b = studio.Batch(sp, out=tmp_path, generate=fake_generate, workers=1)
    assert b.run()["recoloured"] == 6
    drive = FakeDrive()
    sync = DriveSync(drive, lambda: str(tmp_path))
    sync.run_once()
    got = sorted(f for f in drive.files if not f.startswith("_bases/"))
    assert got == sorted([
        "Cotton Mix/Boys/Red/Co-ords/Half sleeve set/m0001_front.jpg", "Cotton Mix/Boys/Red/Co-ords/Half sleeve set/m0001_back.jpg",
        "Cotton Mix/Boys/Red/Half sleeve/m0001_front.jpg", "Cotton Mix/Boys/Red/Half sleeve/m0001_back.jpg",   # single tops, from the co-ord
        "Cotton Mix/Boys/Red/Combo sets/Red-Black/Half sleeve set/m0001_front.jpg", "Cotton Mix/Boys/Red/Combo sets/Red-Black/Half sleeve set/m0001_back.jpg",
        "Cotton Mix/Boys/White/Combo sets/White-Black/Half sleeve set/m0001_front.jpg", "Cotton Mix/Boys/White/Combo sets/White-Black/Half sleeve set/m0001_back.jpg",
        "Cotton Mix/Boys/White/Half sleeve/m0001_front.jpg", "Cotton Mix/Boys/White/Half sleeve/m0001_back.jpg",  # White: no co-ord, single from its combo
    ])
    assert all(size == (2000, 2000) for f, size in drive.files.items() if not f.startswith("_bases/"))
    assert not list((tmp_path / sp.name).glob("m*/*/*.jpg"))   # every finished JPG left the server
    # every photo is on Drive: the base photos follow (a backup), and leave the server to free the disk
    bases = [f for f in drive.files if f.startswith("_bases/")]
    assert sorted(bases) == [f"_bases/{sp.name}/m0001/light-light/back.png", f"_bases/{sp.name}/m0001/light-light/front_main.png"]
    left = [p for p in (tmp_path / sp.name).glob("m*/_base/*/*.png") if "_mask" not in p.name]
    assert not left and len(list((tmp_path / sp.name).glob("m*/_base/*/*.png.archived"))) == 2
    assert list((tmp_path / sp.name).glob("m*/_base/*/*_mask.png"))  # the masks stay (small)
    calls = []

    def counting(prompt, refs):
        calls.append(prompt)
        return fake_generate(prompt, refs)
    again = studio.Batch(sp, out=tmp_path, generate=counting, workers=1).run()
    assert not calls and again["ai_done"] == 0  # the archived shoot is never made (or paid for) again
    assert again["recoloured"] == 0  # and nothing is made again from it
    assert sync.run_once() == 0  # nothing new to upload


def test_photos_already_sent_in_the_batch_layout_are_filed_in_the_catalogue_too(tmp_path, shop_colours):
    import json

    from jagimage.cloud import DriveSync

    class FakeDrive:
        connected = True

        def __init__(self):
            self.files = []

        def upload(self, local, parts, name):
            if parts[0] != "_bases":
                self.files.append("/".join(parts + [name]))

    sp = studio.Spec(category="Kids_Boys", top="HalfSleeveTee", bottom="Shorts", fabric="CottonMix", models=1,
                     colour_pairs=[["Red", "Red"]], poses=["front_main"], one_base=True, keep_png=False)
    studio.Batch(sp, out=tmp_path, generate=fake_generate, workers=1).run()
    drive = FakeDrive()
    assert DriveSync(drive, lambda: str(tmp_path)).run_once() == 1  # the old layout
    assert drive.files == [f"{sp.name}/Red__Red/m0001_front_main.jpg"]
    root = tmp_path / sp.name
    spec = json.loads((root / "spec.json").read_text())
    (root / "spec.json").write_text(json.dumps({**spec, "drive_layout": "catalogue", "free_after_upload": True}))
    drive.files.clear()
    assert DriveSync(drive, lambda: str(tmp_path)).run_once() == 2
    assert sorted(drive.files) == ["Cotton Mix/Boys/Red/Co-ords/Half sleeve set/m0001_front.jpg", "Cotton Mix/Boys/Red/Half sleeve/m0001_front.jpg"]
    assert not list(root.glob("m*/*/*.jpg"))


def test_each_fabric_has_its_own_drive_folder(tmp_path):
    from jagimage import catalogue

    sp = studio.Spec(category="Kids_Girls", top="HalfSleeveTee", bottom="Shorts", fabric="PureCotton", models=1,
                     colour_pairs=[["Red", "Red"]], poses=["front_main"], one_base=True, keep_png=False, drive_layout="catalogue")
    b = studio.Batch(sp, out=tmp_path, generate=fake_generate, workers=1)
    b.run()
    parts = sorted("/".join(f["parts"]) for f in catalogue.files(b))
    assert parts == ["Pure Cotton/Girls/Red/Co-ords/Half sleeve set", "Pure Cotton/Girls/Red/Half sleeve"]


def test_one_shoot_is_recoloured_into_both_fabrics_and_each_goes_to_its_own_folder(tmp_path, shop_colours):
    from jagimage import catalogue
    from jagimage.cloud import DriveSync

    calls = []

    def gen(prompt, refs):
        calls.append(prompt)
        return fake_generate(prompt, refs)
    sp = studio.Spec(category="Kids_Boys", top="HalfSleeveTee", bottom="Shorts", fabric="CottonMix", models=2,
                     colour_pairs=[["Red", "Red", 2], ["Black", "Melange", 2], ["White", "Black", 2]], poses=["front_main"],
                     one_base=True, keep_png=False, drive_layout="catalogue", also_fabrics=["PureCotton", "CottonMix"])
    assert sp.also_fabrics == ["PureCotton"]  # its own fabric is never a twin
    counts = studio.Batch(sp, out=tmp_path, generate=gen, workers=1).run()
    shoots = [p for p in calls if p != studio.RETOUCH_BOTTOMS]
    assert len(shoots) == 2  # one shoot per model, nothing more for the second fabric
    twin = studio.fabric_twin(sp, "PureCotton")
    pure = list(L.colours_for("PureCotton", "Kids_Boys"))
    assert twin.name == "Kids_Boys_HalfSleeveTee_Shorts_PureCotton" and twin.base_from == sp.name
    bottoms = [c for c in L.colours_for("CottonMix", "Kids_Boys") if c != "White"]
    # one bottom range for both fabrics: a Pure Cotton top with the Cotton Mix bottom of its name, else black
    want = [[c, c if c in bottoms else "Black", 2] for c in pure if c != "White"] + [["White", "Black", 2]]
    assert sorted(twin.colour_pairs[:len(pure)]) == sorted(want) and twin.bottom_fabric == "CottonMix"
    assert ["Black", "Melange", 2] in twin.colour_pairs  # the batch's combo fits: Black top, Melange (Cotton Mix) bottom
    assert studio.colour_hex("Green", twin.bfab) == L.COLOURS["CottonMix"]["Green"] != L.COLOURS["PureCotton"]["Green"]
    assert counts["recoloured"] == 2 * 3 + 2 * len(twin.colour_pairs) and counts["errors"] == 0
    assert not (tmp_path / twin.name / "m0001" / "_base").exists()  # the twin reads the Cotton Mix shoot
    drive_files = []

    class FakeDrive:
        connected = True

        def upload(self, local, parts, name):
            drive_files.append("/".join(parts + [name]))
    DriveSync(FakeDrive(), lambda: str(tmp_path)).run_once()
    assert "Cotton Mix/Boys/Red/Co-ords/Half sleeve set/m0001_front.jpg" in drive_files
    assert "Pure Cotton/Boys/Navy/Combo sets/Navy-Black/Half sleeve set/m0001_front.jpg" in drive_files  # no navy bottom
    assert "Pure Cotton/Boys/Red/Co-ords/Half sleeve set/m0001_front.jpg" in drive_files
    assert "Pure Cotton/Boys/Navy/Half sleeve/m0002_front.jpg" in drive_files  # single top cut from the shared base
    assert "Pure Cotton/Boys/White/Combo sets/White-Black/Half sleeve set/m0001_front.jpg" in drive_files


def test_a_combo_added_later_brings_the_base_back_from_drive(tmp_path, shop_colours):
    from jagimage.cloud import DriveSync

    store = {}

    class FakeDrive:
        connected = True

        def upload(self, local, parts, name):
            store["/".join(parts + [name])] = Path(local).read_bytes()
    sp = studio.Spec(category="Kids_Boys", top="HalfSleeveTee", bottom="Shorts", fabric="CottonMix", models=1,
                     colour_pairs=[["Red", "Red"]], poses=["front_main"], one_base=True, keep_png=False,
                     drive_layout="catalogue", free_after_upload=True)
    studio.Batch(sp, out=tmp_path, generate=fake_generate, workers=1).run()
    sync = DriveSync(FakeDrive(), lambda: str(tmp_path))
    sync.run_once()
    front = tmp_path / sp.name / "m0001" / "_base" / "light-light" / "front_main.png"
    assert not front.exists() and studio.archived(front) and f"_bases/{sp.name}/m0001/light-light/front_main.png" in store

    def restore(path):  # what Cloud.restore_base does with the real Drive
        p = Path(path)
        return store["/".join(["_bases", p.parent.parent.parent.parent.name, p.parent.parent.parent.name, p.parent.name, p.name])]
    calls = []

    def gen(prompt, refs):
        calls.append(prompt)
        return fake_generate(prompt, refs)
    sp2 = studio.Spec(**{**sp.__dict__, "colour_pairs": [["Red", "Red"], ["Red", "Black"]]})
    counts = studio.Batch(sp2, out=tmp_path, generate=gen, workers=1, restore=restore).run()
    assert not calls and counts["recoloured"] == 1 and counts["recolour_skipped"] == 1  # only the new combo, no AI
    assert front.exists() and not studio.archived(front)
    sync.run_once()  # uploaded, then the base goes back to Drive
    assert "Cotton Mix/Boys/Red/Combo sets/Red-Black/Half sleeve set/m0001_front.jpg" in store
    assert not front.exists() and studio.archived(front)


def test_pure_cotton_men_go_to_the_cottonmens_folder(tmp_path):
    from jagimage import catalogue

    sp = studio.Spec(category="Men", top="HalfSleeveTee", bottom="Shorts", fabric="PureCotton", models=1,
                     colour_pairs=[["Red", "Red"]], poses=["front_main"], one_base=True, keep_png=False, drive_layout="catalogue")
    b = studio.Batch(sp, out=tmp_path, generate=fake_generate, workers=1)
    b.run()
    assert sorted("/".join(f["parts"]) for f in catalogue.files(b)) == [
        "Pure Cotton/cottonmens/Red/Co-ords/Half sleeve set", "Pure Cotton/cottonmens/Red/Half sleeve"]


def test_photos_held_for_review_do_not_keep_the_bases_on_the_server(tmp_path, shop_colours):
    import json

    from jagimage.cloud import DriveSync

    class FakeDrive:
        connected = True

        def __init__(self):
            self.files = {}

        def upload(self, local, parts, name):
            self.files["/".join(parts + [name])] = 1

    sp = studio.Spec(category="Kids_Boys", top="HalfSleeveTee", bottom="Shorts", fabric="CottonMix", models=1,
                     colour_pairs=[["Red", "Red"]], poses=["front_main", "back"], also_fabrics=[],
                     one_base=True, keep_png=False, drive_layout="catalogue", free_after_upload=True)
    b = studio.Batch(sp, out=tmp_path, generate=fake_generate, workers=1)
    b.run()
    root = tmp_path / sp.name
    spec = json.loads((root / "spec.json").read_text())
    (root / "spec.json").write_text(json.dumps({**spec, "qc_agent": True}))
    for qc in root.glob("m*/*/qc.json"):  # the QC agent passed the front and held the back
        rows = json.loads(qc.read_text())
        rows["front_main"]["check"] = {"passed": True, "problems": []}
        rows["back"]["check"] = {"passed": False, "held": True, "problems": ["bleed"]}
        qc.write_text(json.dumps(rows))
    drive = FakeDrive()
    DriveSync(drive, lambda: str(tmp_path)).run_once()
    assert list(root.glob("m*/*/back_*.jpg")) and not list(root.glob("m*/*/front_main_*.jpg"))  # held stays, passed went
    assert not [p for p in root.glob("m*/_base/*/*.png") if "_mask" not in p.name]  # the bases went to Drive anyway
    assert any(f.startswith(f"_bases/{sp.name}/") for f in drive.files)


def test_base_archiving_skips_files_still_being_written(tmp_path, shop_colours):
    from jagimage.cloud import DriveSync

    class FakeDrive:
        connected = True

        def __init__(self):
            self.files = {}

        def upload(self, local, parts, name):
            self.files["/".join(parts + [name])] = 1

    sp = studio.Spec(category="Kids_Boys", top="HalfSleeveTee", bottom="Shorts", fabric="CottonMix", models=1,
                     colour_pairs=[["Red", "Red"]], poses=["front_main", "back"], also_fabrics=[],
                     one_base=True, keep_png=False, drive_layout="catalogue", free_after_upload=True)
    b = studio.Batch(sp, out=tmp_path, generate=fake_generate, workers=1)
    b.run()
    front = b.base_path(1, ("light", "light"), "front_main")
    (front.parent / "back.tmp.png").write_bytes(front.read_bytes())  # a new shot half written
    drive = FakeDrive()
    sync = DriveSync(drive, lambda: str(tmp_path))
    sync.run_once()
    assert not sync.status.get("bases_error")
    assert sorted(f for f in drive.files if f.startswith("_bases/")) == [
        f"_bases/{sp.name}/m0001/light-light/back.png", f"_bases/{sp.name}/m0001/light-light/front_main.png"]


def test_a_model_with_a_wrong_base_is_made_again_from_scratch(tmp_path, shop_colours):
    from jagimage.cloud import DriveSync

    class FakeDrive:
        connected = True

        def __init__(self):
            self.files = []

        def upload(self, local, parts, name):
            self.files.append("/".join(parts + [name]))

    sp = studio.Spec(category="Kids_Boys", top="FullSleeveTee", bottom="Trackpants", fabric="CottonMix", models=2,
                     colour_pairs=[["Red", "Red"]], poses=["front_main", "back"], also_fabrics=["PureCotton"],
                     one_base=True, keep_png=False, drive_layout="catalogue", free_after_upload=True)
    b = studio.Batch(sp, out=tmp_path, generate=fake_generate, workers=1)
    b.run()
    drive = FakeDrive()
    DriveSync(drive, lambda: str(tmp_path)).run_once()
    twin = tmp_path / studio.fabric_twin(sp, "PureCotton").name
    assert any("m0002" in f for f in drive.files) and (twin / "m0002").exists()
    assert studio.forget_models(b.root, [2], [twin]) == 2
    assert not (b.root / "m0002").exists() and not (twin / "m0002").exists()
    assert not [x for x in (b.root / "_drive.txt").read_text().splitlines() if x.startswith("m0002/")]
    calls = []

    def counting(prompt, refs):
        calls.append(prompt)
        return fake_generate(prompt, refs)
    again = studio.Batch(sp, out=tmp_path, generate=counting, workers=1).run()
    assert len(calls) == 2 and again["recoloured"] >= 2  # model 2's front and back shot again; model 1 untouched
    drive.files.clear()
    DriveSync(drive, lambda: str(tmp_path)).run_once()
    assert drive.files and all("m0002" in f for f in drive.files if not f.startswith("_bases/"))


def test_a_wrong_back_is_shot_again_from_its_front_on_drive(tmp_path, shop_colours):
    # a back made from its own front: when that front had moved to Drive, the back was skipped for ever
    from jagimage.cloud import DriveSync

    store = {}

    class FakeDrive:
        connected = True

        def upload(self, local, parts, name):
            store["/".join(parts + [name])] = Path(local).read_bytes()
    sp = studio.Spec(category="Kids_Boys", top="HalfSleeveTee", bottom="Shorts", fabric="CottonMix", models=1,
                     colour_pairs=[["Red", "Red"]], poses=["front_main", "back"], one_base=True, keep_png=False,
                     drive_layout="catalogue", free_after_upload=True, also_fabrics=[])
    studio.Batch(sp, out=tmp_path, generate=fake_generate, workers=1).run()
    DriveSync(FakeDrive(), lambda: str(tmp_path)).run_once()
    front = tmp_path / sp.name / "m0001" / "_base" / "light-light" / "front_main.png"
    assert studio.archived(front) and not front.exists()
    assert studio.forget_poses(tmp_path / sp.name, [1], ["back"]) >= 1
    assert studio.archived(front)  # the front is kept

    def restore(path):
        p = Path(path)
        return store["/".join(["_bases", p.parent.parent.parent.parent.name, p.parent.parent.parent.name, p.parent.name, p.name])]
    calls = []

    def gen(prompt, refs):
        calls.append(refs)
        return fake_generate(prompt, refs)
    counts = studio.Batch(sp, out=tmp_path, generate=gen, workers=1, restore=restore).run()
    assert len(calls) == 1 and str(front) in calls[0]  # only the back, made from the front brought back
    assert counts["recoloured"] == 1 and (tmp_path / sp.name / "m0001" / "_base" / "light-light" / "back.png").exists()


def test_a_finished_model_goes_to_drive_while_its_batch_is_still_going(tmp_path, shop_colours):
    """A big batch's base photos don't fit on the server: each model, once its photos in every fabric are made and
    uploaded, sends its bases to Drive at once (not when the whole batch is done)."""
    from jagimage.cloud import DriveSync

    store = {}

    class FakeDrive:
        connected = True

        def upload(self, local, parts, name):
            store["/".join(parts + [name])] = 1
    sp = studio.Spec(category="Kids_Boys", top="HalfSleeveTee", bottom="Shorts", fabric="PureCotton", models=2,
                     colour_pairs=[["Red", "Red"]], poses=["front_main"], one_base=True, keep_png=False,
                     drive_layout="catalogue", free_after_upload=True, also_fabrics=["CottonMix"])
    b = studio.Batch(sp, out=tmp_path, generate=fake_generate, workers=1)
    (tmp_path / sp.name).mkdir(parents=True)
    (tmp_path / sp.name / "spec.json").write_text(__import__("json").dumps(__import__("dataclasses").asdict(sp)))
    b.run_model(1)  # model 1 done in both fabrics; model 2 not made yet (the batch is still going)
    twin = tmp_path / studio.fabric_twin(sp, "CottonMix").name
    assert (tmp_path / sp.name / "m0001" / studio.MODEL_DONE).exists() and list(twin.glob("m0001/*/*.jpg"))
    DriveSync(FakeDrive(), lambda: str(tmp_path)).run_once()
    front = tmp_path / sp.name / "m0001" / "_base" / "light-light" / "front_main.png"
    assert not front.exists() and studio.archived(front)  # left the server
    assert f"_bases/{sp.name}/m0001/light-light/front_main.png" in store
    assert any(k.startswith("Cotton Mix/") for k in store) and any(k.startswith("Pure Cotton/") for k in store)
    assert not (tmp_path / sp.name / "_complete").exists()


def test_a_twin_colour_with_no_shoot_doesnt_keep_a_model_unfinished(tmp_path, shop_colours):
    """The twin's list may have a light top on dark bottoms, a shoot the source batch doesn't make (never made
    before either): the model still finishes, so its bases can go to Drive."""
    sp = studio.Spec(category="Kids_Boys", top="HalfSleeveTee", bottom="Shorts", fabric="PureCotton", models=1,
                     colour_pairs=[["Red", "Red"]], poses=["front_main"], one_base=True, keep_png=False,
                     drive_layout="catalogue", free_after_upload=True, also_fabrics=["CottonMix"])
    b = studio.Batch(sp, out=tmp_path, generate=fake_generate, workers=1)
    b.run_model(1)
    twin = b.twins()[0]
    shoots = {twin.spec.base_key(t, bt) for t, bt in twin.spec.pairs(1)}
    assert (tmp_path / sp.name / "m0001" / studio.MODEL_DONE).exists(), shoots


def test_a_new_ai_photo_waits_while_the_disk_is_nearly_full(tmp_path, shop_colours, monkeypatch):
    import threading

    sp = studio.Spec(category="Kids_Boys", top="HalfSleeveTee", bottom="Shorts", fabric="PureCotton", models=1,
                     colour_pairs=[["Red", "Red"]], poses=["front_main"], one_base=True, keep_png=False)
    events, calls = [], []
    b = studio.Batch(sp, out=tmp_path, generate=lambda p, r: calls.append(p) or fake_generate(p, r), workers=1,
                     on_event=events.append)
    monkeypatch.setattr(studio, "MIN_FREE_BYTES", 10 ** 18)  # never enough
    monkeypatch.setattr(studio, "DISK_WAIT_S", 0.05)
    threading.Timer(0.3, b.stop.set).start()  # the person stops the run while it waits
    b.run_model(1)
    assert not calls and any(e["kind"] == "waiting" for e in events)  # nothing made (or paid for) on a full disk


def test_a_new_run_clears_its_models_old_finished_marks(tmp_path, shop_colours):
    """An earlier run's 'finished' mark let the Drive sync take a model's base photos while a new batch-mode run
    still needed them as references."""
    sp = studio.Spec(category="Kids_Boys", top="HalfSleeveTee", bottom="Shorts", fabric="PureCotton", models=1,
                     colour_pairs=[["Red", "Red"]], poses=["front_main"], one_base=True, keep_png=False)
    b = studio.Batch(sp, out=tmp_path, generate=fake_generate, workers=1)
    b.model_dir(1).mkdir(parents=True)
    (b.model_dir(1) / studio.MODEL_DONE).write_text("{}")
    b.run("bases")
    assert not (b.model_dir(1) / studio.MODEL_DONE).exists()


def test_a_photo_already_on_drive_leaves_the_server_in_a_later_round(tmp_path, shop_colours):
    """A JPG whose files all reached Drive earlier, but that was still on the disk (it was not freed in the round
    that sent it, e.g. a restart), goes in the next round even when nothing else is sent."""
    from PIL import Image

    from jagimage.cloud import DriveSync

    class FakeDrive:
        connected = True

        def upload(self, local, parts, name):
            pass

    sp = studio.Spec(category="Kids_Boys", top="HalfSleeveTee", bottom="Shorts", fabric="CottonMix", models=1,
                     colour_pairs=[["Red", "Red"]], poses=["front_main"], one_base=True, keep_png=False,
                     drive_layout="catalogue", free_after_upload=True)
    b = studio.Batch(sp, out=tmp_path, generate=fake_generate, workers=1)
    b.run()
    sync = DriveSync(FakeDrive(), lambda: str(tmp_path))
    sync.run_once()
    root = tmp_path / sp.name
    # put a finished JPG back, as if it had stayed on the server although Drive has all its files
    rel = (root / "_freed.txt").read_text().splitlines()[0]
    (root / rel).parent.mkdir(parents=True, exist_ok=True)  # its folder may have been folded away meanwhile
    Image.new("RGB", (2000, 2000)).save(root / rel)
    assert (root / rel).exists()
    sync.run_once()
    assert not (root / rel).exists()
