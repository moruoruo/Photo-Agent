"""End-to-end checks using synthetic frames, temporary kits and mock HTTP only."""
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
from PIL import Image
import toml
import yaml

from agent.agent_core import AgentCore
from agent.evaluation import Trial, _render
from trainer import drafts, memory
from trainer.review import Review, Batch


class ExportTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name).resolve()
        self.source = root / "album"
        self.source.mkdir()
        self.kits = root / "kits"
        config = yaml.safe_load(Path("config/config.example.yaml").read_text("utf-8"))
        config["training"]["output_dir"] = str(self.kits)
        config["storage"].update(sqlite_db=str(root / "db"), skills_dir=str(root / "skills"))
        path = root / "settings.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        self.app = AgentCore(str(path), str(root / "missing.yaml"))
        self.addCleanup(self.app.db.conn.close)
        self.source_file = self.source / "start.png"
        img = Image.new("RGB", (420, 210), "red")
        img.paste("blue", (210, 0, 420, 210))
        img.save(self.source_file)

    def export(self, style="dusk", **options):
        result = self.app.train_from_folder(self.source, style, **options)
        self.assertNotIn("error", result)
        return Review.open(self.kits, Path(result["run_dir"]).name), result["report"]

    def test_inherit_by_bytes_only_and_keep_new_trigger(self):
        first, _ = self.export()
        first.save("a tram")
        self.source_file.rename(self.source / "zz-renamed.png")
        Image.new("RGB", (640, 480), "yellow").save(self.source_file)
        later, report = self.export(trigger_word="changed")
        self.assertEqual(report["export_status"], dict(clean=1, stale_crop=0, unreviewed=1))
        self.assertEqual(later.at(1).snapshot, "changed, a tram")
        self.assertEqual(Review.open(self.kits, later.kit.name, "needs_review").ids, ("0000",))
        self.assertEqual(self.export(style="new")[1]["export_status"]["clean"], 0)
        self.assertEqual(self.export(inherit=False)[0].status, "unlinked")
        self.assertNotIn("zz-renamed.png", (later.kit / "framing.json").read_text("utf-8"))

    def test_stale_crop_confirm_and_override(self):
        original = self.source_file.read_bytes()
        first, _ = self.export(framing="left")
        first.save("red wall")
        right, _ = self.export(framing="right")
        self.assertEqual((right.status, right.description), ("stale_crop", "red wall"))
        revised = right.recrop("left")
        self.assertEqual(revised.image().getpixel((300, 300))[0], 254)
        with self.assertRaises(ValueError):
            right.save("wrong crop")
        self.assertEqual(revised.save(revised.description).status, "clean")
        inherited, _ = self.export(framing="right")
        self.assertEqual(inherited.frames[inherited.key]["anchor"], "left")
        self.assertEqual(self.export(framing="right", overrides=False)[0].status, "stale_crop")
        self.assertEqual(self.source_file.read_bytes(), original)
        self.source_file.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            inherited.recrop("center")

    def test_replaced_export_cannot_poison_history(self):
        first, _ = self.export()
        page = first.save("a red wall")
        Image.new("RGB", (1024, 1024), "green").save(page.path.with_suffix(".jpg"))
        reloaded = Review.open(self.kits, page.kit.name, "needs_review")
        self.assertEqual(reloaded.status, "image_changed")
        with self.assertRaises(ValueError):
            reloaded.save("a forest")
        self.assertEqual(self.export()[0].description, "a red wall")

    def test_cache_and_forget(self):
        first, _ = self.export()
        first.save("street")
        first.path.with_suffix(".npz").touch()
        with self.assertRaises(ValueError):
            first.recrop("bottom")
        with self.assertRaises(ValueError):
            first.at(0).save("new text")
        with self.assertRaises(ValueError):
            memory.clear(self.kits, "")
        memory.clear(self.kits, "CLEAR")
        self.assertEqual(first.at(0).status, "unlinked")
        self.assertEqual(self.export()[0].status, "unreviewed")
        self.assertIn("street", first.path.read_text("utf-8"))

    def test_bucket_config_duplicates_and_exposure(self):
        (self.source / "copy.png").write_bytes(self.source_file.read_bytes())
        page, report = self.export(framing="bucket", exposures=12)
        with Image.open(page.path.with_suffix(".jpg")) as copy:
            self.assertEqual(copy.size, (420, 210))
        self.assertEqual((report["pairs"], report["similar"], report["steps"]), (2, 1, 24))
        self.assertEqual(Review.open(self.kits, page.kit.name, "similar").ids, ("0001",))
        config = toml.load(str(next(page.kit.glob("*.toml"))))
        self.assertTrue(config["enable_bucket"] and config["bucket_no_upscale"])
        self.assertLess(config["lr_warmup_steps"], 24)
        with self.assertRaises(ValueError):
            page.recrop("left")

    def test_batch_preview_conflict_undo_and_no_auto_approval(self):
        Image.new("RGB", (200, 100), "green").save(self.source / "two.png")
        page, _ = self.export()
        self.assertEqual(len(Review.open(self.kits, page.kit.name, "issues").ids), 2)
        plan = Batch.preview(page, "dusk style photo", "a tram")
        self.assertNotIn("tram", page.path.read_text("utf-8"))
        changed = plan.apply(page)
        self.assertEqual(changed.snapshot, "pa_dusk, a tram")
        self.assertEqual(changed.status, "unreviewed")
        self.assertEqual(self.export()[1]["export_status"]["clean"], 0)
        restored = plan.apply(changed, undo=True)
        self.assertEqual(restored.snapshot, page.snapshot)
        page.at(1).save("local edit")
        with self.assertRaises(ValueError):
            plan.apply(restored)
        self.assertEqual(page.path.read_text("utf-8"), page.snapshot)

    @patch("trainer.drafts.local")
    def test_local_drafts_see_export_and_skip_approved(self, local):
        def mock(paths):
            with Image.open(paths[0]) as im:
                self.assertEqual(im.size, (1024, 1024))
            yield "a street", "mock"
        local.side_effect = mock
        page, report = self.export(caption_mode="local")
        self.assertEqual(report["providers"], ["mock"])
        self.assertEqual(page.description, "a street")
        page.save(page.description)
        self.assertEqual(self.export(caption_mode="local")[1]["local_captions"], 0)
        local.assert_called_once()
        local.side_effect = ValueError("no model")
        failed, report = self.export(style="other", caption_mode="local")
        self.assertTrue(report["notices"])
        self.assertIn("style photo", failed.description)
        self.assertEqual(len(drafts.warnings("moody, 街道")), 2)

    @patch("trainer.drafts.online")
    def test_opt_in_online_sees_only_export(self, online):
        self.app.api_keys = {"deepseek": {"api_key": "fixture"}}
        self.export()
        online.assert_not_called()
        def mock(path, config):
            self.assertTrue(path.is_relative_to(self.kits))
            self.assertEqual(path.suffix, ".jpg")
            return "buildings", "online"
        online.side_effect = mock
        page, report = self.export(use_ai=True)
        self.assertEqual((page.description, report["online_captions"]), ("buildings", 1))


class TrialTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.args = ["base.safetensors", "a.safetensors", "", "pa", "pier", "0", "0.75"]

    def test_fixed_controls_and_model_pairs(self):
        self.args[2] = "b.safetensors"
        trial = Trial.create(self.root, *self.args)
        self.assertEqual((len(trial.jobs), len(trial.pairs)), (3, 3))
        base, a, b = [item["graph"] for item in trial.jobs.values()]
        self.assertNotIn("10", base)
        self.assertEqual(a["10"]["inputs"]["strength_clip"], 0.75)
        self.assertEqual(b["10"]["inputs"]["lora_name"], "b.safetensors")
        for graph in (base, a, b):
            self.assertEqual(graph["3"]["inputs"]["seed"], 0)
            self.assertEqual(graph["4"]["inputs"]["ckpt_name"], "base.safetensors")
            self.assertEqual(graph["6"]["inputs"]["text"], "pa, pier")
        with self.assertRaises(ValueError):
            trial.render("https://remote.invalid:8188")
        with self.assertRaises(ValueError):
            trial.begin()

    def test_conceal_until_finished(self):
        self.args[-1] = "0.6,0.9"
        trial = Trial.create(self.root, *self.args)
        for i, key in enumerate(trial.jobs):
            Image.new("RGB", (1024, 1024), (10*i, 200, 60)).save(trial.path(key))
        trial.begin()
        title, left, right = trial.current()
        self.assertEqual(title, "1/2 · pier")
        self.assertFalse(left.info or right.info)
        self.assertIsNone(trial.vote("tie", "both"))
        stats = trial.vote("right", "none")
        self.assertEqual(sum(x["wins"] for x in stats.values()), 1)
        self.assertEqual(sum(x["leakage"] for x in stats.values()), 2)
        self.assertEqual(stats, json.loads((trial.folder / "summary.json").read_text("utf-8")))

    def test_local_comfy_contract(self):
        buf = BytesIO()
        Image.new("RGB", (1024, 1024), "orange").save(buf, format="PNG")
        def reply(request):
            if request.url.path == "/prompt":
                self.assertIn("prompt", json.loads(request.content))
                return httpx.Response(200, json={"prompt_id": "abc"})
            if request.url.path == "/history/abc":
                images = [dict(filename="example.png", subfolder="", type="output")]
                return httpx.Response(200, json={"abc": {"outputs": {"9": {"images": images}}}})
            self.assertEqual(request.url.path, "/view")
            return httpx.Response(200, content=buf.getvalue())
        with httpx.Client(base_url="http://localhost:8188", transport=httpx.MockTransport(reply)) as client:
            self.assertTrue(_render(client, {}, 5).startswith(b"\x89PNG"))
