"""v0.1.0 acceptance tests. Synthetic data, no model downloads or trainer required."""
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageCms
import toml

from agent.study import Study
from trainer import memory
from trainer.config_generator import checkpoints
from trainer.run_sdxl import inspect_kit, checkpoint_info, run
from trainer.framing import frame_image
import test_v7


def icc():
    """Test matrix based on the first review's synthetic wide-gamut RGB fixture."""
    xyz=lambda t: b'XYZ '+bytes(4)+struct.pack('>iii',*[round(x*65536) for x in t])
    curve=b'curv'+bytes(4)+struct.pack('>IH',1,563)
    content={b'wtpt':xyz((0.9642,1.0,0.8249)), b'rXYZ':xyz((.6097,.3111,.0195)),b'gXYZ':xyz((.2053,.6257,.0609)),b'bXYZ':xyz((.1492,.0632,.7446)),b'rTRC':curve,b'gTRC':curve,b'bTRC':curve}
    start=132+12*len(content)
    index,data=b'',b''
    for tag,item in content.items():
        index+=struct.pack('>4sII',tag,start+len(data),len(item))
        data+=item+bytes(-len(item)%4)
    h=bytearray(128)
    struct.pack_into('>I',h,0,start+len(data))
    h[8:24]=bytes([2,16,0,0])+b'mntrRGB XYZ '
    h[36:40]=b'acsp'
    h[68:80]=content[b'wtpt'][8:]
    return bytes(h)+struct.pack('>I',len(content))+index+data


class PreparationTests(unittest.TestCase):
    setUp = test_v7.ExportTests.setUp
    export = test_v7.ExportTests.export

    def test_color_export_preview_recrop_and_bucket(self):
        img = Image.new("RGB", (300, 120), (235, 140, 50))
        img.save(self.source_file, icc_profile=icc())
        target = ImageCms.profileToProfile(img, ImageCms.ImageCmsProfile(io.BytesIO(icc())),
                                           ImageCms.createProfile("sRGB")).getpixel((0, 0))
        self.assertNotEqual(target, (235, 140, 50))
        proof, details = frame_image(self.source_file, "center", preview=True)
        self.assertEqual(details["color"], "converted_srgb")
        self.assertEqual(proof.getpixel((520, 100)), target)
        page, report = self.export()
        self.assertEqual(report["colors"]["converted_srgb"], 1)
        def verify(p):
            with Image.open(p.path.with_suffix(".jpg")) as result:
                self.assertNotIn("icc_profile", result.info)
                self.assertLessEqual(max(abs(a-b) for a, b in zip(result.getpixel((60, 60)), target)), 2)
        verify(page)
        verify(page.recrop("left"))
        verify(self.export(framing="bucket")[0])

    def test_malformed_color_profile_warns(self):
        Image.new("RGB", (100, 100)).save(self.source_file, icc_profile=b"bad")
        _, report = self.export()
        self.assertEqual(report["colors"]["invalid_icc"], 1)
        self.assertTrue(report["notices"])

    def test_bucket_roundtrip_and_upgrade(self):
        p, _ = self.export()
        p.recrop("right").save("blue wall")
        with memory.ledger(self.kits) as db:
            db.execute("DROP TABLE versions")  # Simulate a V7 library.
        b, _ = self.export(framing="bucket")
        self.assertEqual(b.status, "stale_crop")
        b.save("two walls")
        square, _ = self.export()
        self.assertEqual(square.frames[square.key]["anchor"], "right")
        self.assertEqual((square.status, square.description), ("clean", "blue wall"))
        self.assertEqual(self.export(framing="bucket")[0].description, "two walls")
        memory.clear(self.kits, "CLEAR")
        self.assertEqual(self.export()[0].status, "unreviewed")

    def test_trigger_experiment_does_not_overwrite_description(self):
        p, _ = self.export()
        p.save("street")
        t, r = self.export(trigger_word="xyz", caption_mode="trigger")
        self.assertEqual(t.snapshot, "xyz")
        self.assertEqual(t.save("").snapshot, "xyz")
        self.assertEqual(r["templates"], 0)
        self.assertEqual(self.export()[0].description, "street")

    def test_online_coverage_and_failure(self):
        for i in range(31):
            Image.new("RGB", (64, 48)).save(self.source / f"{i}.jpg")
        self.app.api_keys = {"deepseek": {"api_key": "mock"}}
        with patch("trainer.drafts.online", side_effect=[("street", "mock"), ValueError("stop")]):
            _, r = self.export(framing="bucket", use_ai=True)
        self.assertEqual((r["online_planned"], r["online_unsampled"], r["online_unfinished"]), (30, 2, 29))
        self.assertEqual((r["online_captions"], r["templates"]), (1, 31))
        self.assertTrue(any("Online sample" in note for note in r["notices"]))
        self.assertTrue(any("drafts stopped" in note for note in r["notices"]))

    def test_trainer_handoff(self):
        self.assertEqual(checkpoints(720), [240,480,720])
        self.assertEqual(checkpoints(500), [167,334,500])
        self.app.config["generation"]["model_id"] = str(self.source.parent / "base.safetensors")
        p, _ = self.export(exposures=20)
        root = self.source.parent / "kohya"
        script = root / "sdxl_train_network.py"
        interpreter = root / ".venv/Scripts/python.exe"
        interpreter.parent.mkdir(parents=True)
        interpreter.touch()
        script.touch()
        model = self.source.parent / "base.safetensors"
        model.touch()
        info, python, actual, cfg = inspect_kit(p.kit, root)
        self.assertEqual((info["missing"], python, actual), ([], interpreter, script))
        self.assertEqual((cfg["lr_scheduler"], cfg["optimizer_type"]), ("cosine", "Adafactor"))
        with patch("trainer.run_sdxl.subprocess.run") as launch:
            run(p.kit, root)
            launch.assert_not_called()
            def execute(cmd, **kwargs):
                if "-c" in cmd:
                    return unittest.mock.Mock(returncode=0, stdout="device")
                out = p.kit / "smoke_output"
                self.assertEqual(toml.load(str(out / "used.toml"))["max_train_steps"], 6)
                for step in (2, 4, 6):
                    header = json.dumps({"__metadata__": {"ss_steps": str(step)}}).encode()
                    (out / f"{step}.safetensors").write_bytes(len(header).to_bytes(8,"little")+header)
                return unittest.mock.Mock(returncode=0)
            launch.side_effect = execute
            run(p.kit, root, True, True)
            result = json.loads((p.kit / "smoke_output/training.json").read_text("utf-8"))
            self.assertEqual(result["unverified_steps"], [])
            with self.assertRaises(ValueError):
                run(p.kit, root, True, True)
        with self.assertRaises(ValueError):
            checkpoint_info(model)


class StudyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def create(self):
        Image.new("RGB", (50, 80)).save(self.root / "photo.jpg")
        study = Study.create(self.root, "base.safetensors", "a.safetensors", "b.safetensors",
                             "pa", "shore\nsnow", "42,9", "0.8", "c.safetensors", references=str(self.root))
        for i,key in enumerate(study.jobs):
            Image.new("RGB", (1024,1024), (i, 12, 40)).save(study.path(key))
        return study

    def test_controls_unique_resume_and_scores(self):
        study = self.create()
        self.assertEqual(len(study.references()), 1)
        self.assertEqual(len(study.jobs), 20)
        group = study.pairs[0]
        prompts = [study.jobs[k]["graph"]["6"]["inputs"]["text"] for k in group]
        self.assertEqual(prompts, ["shore"] + ["pa, shore"]*4)
        self.assertEqual(len(set(k for row in study.pairs for k in row)), 20)
        study.begin()
        self.assertIsNone(study.rate("tie", ["A"], ["A"], ["B"]))
        self.assertFalse((study.folder / "summary.json").exists())
        page = Study.load(self.root, study.folder.name)
        self.assertEqual(page.pairs, study.pairs)
        self.assertEqual(page.current()[0], study.current()[0])
        for row in page.pairs[1:]:
            index = next(i for i,k in enumerate(row) if page.jobs[k]["model"] == "b.safetensors")
            stats = page.rate(chr(65+index), [], [], [])
        self.assertEqual(stats["versions"]["b.safetensors × 0.8"]["scene_wins"], 2)
        self.assertEqual(sum(v["usable"] for v in stats["versions"].values()), 18)
        self.assertEqual(stats, Study.load(self.root, page.folder.name).summary())
        with self.assertRaises(ValueError):
            study.rate("A", [], [], [])

    def test_reject_missing_swapped_and_unsafe_paths(self):
        s = self.create()
        with self.assertRaises(ValueError):
            Study.load(self.root, "../outside")
        s.begin()
        s.path(s.pairs[0][0]).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            Study.load(self.root, s.folder.name)
        with self.assertRaises(ValueError):
            s.rate("A", [], [], [])

    def test_import_panel_reveal(self):
        for i in range(3):
            Image.new("RGB", (1024,1024), (0,0,i)).save(self.root / f"secret{i}.png")
        study = Study.from_folder(self.root, str(self.root))
        with self.assertRaises(ValueError):
            study.render("http://localhost:8188")
        study.begin()
        title, images = study.current()
        self.assertNotIn("secret", title)
        self.assertEqual([label for img, label in images], list("ABC"))
        report = study.rate("none", [], [], [])
        self.assertEqual(report["source"], "imported")
        self.assertIn("secret2", report["versions"])

    def test_forty_image_design(self):
        study = Study.create(self.root, "base.safetensors", "a.safetensors", "b.safetensors",
                             "pa", "pier\nsnow\ncoffee\nstation", "42,101", "0.8", "c.safetensors")
        self.assertEqual((len(study.jobs),len(study.pairs)), (40,8))
        for panel in study.pairs:
            self.assertEqual(len({study.jobs[key]["seed"] for key in panel}), 1)
