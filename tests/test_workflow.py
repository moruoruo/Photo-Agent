"""Offline regression tests. All working files live inside temporary directories."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import toml
import yaml

from agent.agent_core import AgentCore
from trainer.demo import run_demo
from trainer.photo_scanner import PhotoScanner


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "测试 library"
        self.root.mkdir()
        self.source = self.root / "portrait"
        self.source.mkdir()
        config = yaml.safe_load(Path("config/config.example.yaml").read_text("utf-8"))
        config["training"].update(output_dir=str(self.root / "kits"),
                                  kohya_ss_path=str(self.root / "kohya"))
        config["generation"]["model_id"] = str(self.root / "base.safetensors")
        config["storage"].update(sqlite_db=str(self.root / "index.db"),
                                 skills_dir=str(self.root / "skills"))
        path = self.root / "test.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        self.agent = AgentCore(str(path), str(self.root / "no-key.yaml"))
        self.addCleanup(self.agent.db.conn.close)

    def photo(self, name="a.jpg", color="red"):
        path = self.source / name
        path.parent.mkdir(exist_ok=True)
        exif = Image.Exif()
        exif[315] = "private"
        Image.new("RGB", (960, 640), color).save(path, exif=exif)
        return path

    @patch("httpx.Client.send", side_effect=AssertionError("network used"))
    def test_demo_is_local_even_with_key(self, send):
        self.agent.api_keys = {"deepseek": {"api_key": "test-only"}}
        result = run_demo(self.agent)
        send.assert_not_called()
        root = Path(result["run_dir"])
        report = json.loads((root / "report.json").read_text("utf-8"))
        self.assertEqual(report["pairs"], 3)
        self.assertEqual(report["online_captions"], 0)
        self.assertEqual(report["upscaled_candidates"], 1)
        self.assertIn("SDXL checkpoint", report["missing"])
        self.assertFalse(list(root.rglob("*.safetensors")))
        self.assertEqual(self.agent.get_status()["skills_count"], 0)

    def test_same_filename_and_corrupt_input(self):
        first = self.photo("set1/IMG.JpG")
        original = first.read_bytes()
        self.photo("set2/IMG.JpG", "blue")
        (self.source / "broken.png").write_bytes(b"invalid")
        result = self.agent.train_from_folder(str(self.source), "Blue Hour", "pa_blue")
        self.assertEqual(result["report"]["skipped"], 1)
        folder = Path(result["steps"]["kohya_format"]["image_folder"])
        images = sorted(folder.glob("*.jpg"))
        self.assertEqual(len(images), 2)
        self.assertNotEqual(images[0].read_bytes(), images[1].read_bytes())
        for path in images:
            with Image.open(path) as image:
                self.assertEqual(image.size, (1024, 1024))
                self.assertFalse(image.getexif())
            self.assertEqual(path.with_suffix(".txt").read_text("utf-8"), "pa_blue, Blue Hour style photo")
        self.assertEqual(first.read_bytes(), original)

    def test_repeat_keeps_old_run_separate(self):
        self.photo()
        self.photo("b.jpg")
        first = self.agent.train_from_folder(str(self.source), "蓝调")
        (self.source / "b.jpg").unlink()
        second = self.agent.train_from_folder(str(self.source), "蓝调")
        self.assertNotEqual(first["run_dir"], second["run_dir"])
        for result, n in ((first, 2), (second, 1)):
            self.assertEqual(len(list(Path(result["run_dir"]).rglob("*.jpg"))), n)

    def test_kohya_handoff(self):
        result = run_demo(self.agent)
        root = Path(result["run_dir"])
        config = toml.load(str(root / "train_demo.toml"))
        self.assertEqual(Path(config["train_data_dir"]), root / "kohya_format")
        self.assertEqual(Path(config["pretrained_model_name_or_path"]), self.root / "base.safetensors")
        self.assertEqual(config["output_name"], "demo_lora")
        self.assertTrue((root / "demo_lora.yaml").is_file())
        self.assertIn(str(root / "train_demo.toml"), result["training_command"])
        self.assertIn("sdxl_train_network.py", result["training_command"])
        self.assertTrue((root / "kohya_format/5_demo/0000.txt").is_file())

    def test_invalid_paths_and_style(self):
        self.photo()
        for name in ("../escape", "bad/name", "bad:name", "unsafe%path", "CON"):
            self.assertIn("error", self.agent.train_from_folder(str(self.source), name))
        self.assertIn("error", self.agent.train_from_folder(str(self.root)))
        self.assertIn("error", self.agent.train_from_folder(str(self.source), use_ai=True))
        self.assertFalse((self.root / "kits").exists())

    def test_catalog_uses_same_exporter(self):
        self.photo("ABC.JpG")
        scanner = PhotoScanner(self.agent.db)
        self.assertEqual(scanner.scan(str(self.source))["total"], 1)
        self.assertEqual(scanner.get_style_summary(), {"人像": 1})
        result = self.agent.train_skill_pipeline("人像")
        self.assertEqual(result["report"]["pairs"], 1)

    def test_explicit_base_model_never_auto_matches(self):
        with patch.object(self.agent.skill_manager, "match_skills") as match, \
             patch.object(self.agent.generator, "generate", return_value={"success": True}) as generate:
            self.agent.chat("market at dusk", skill_names=[])
            match.assert_not_called()
            self.assertEqual(generate.call_args.args[1], [])

    def test_comfy_graph_is_local_and_chains_adapters(self):
        graph = self.agent.generator._prepare_workflow(
            {"prompt": "blue hour", "width": 832, "height": 1216, "seed": 12,
             "sampler": "DPM++ 2M Karras", "skill_weights": {"fog": 0.5}},
            [{"name": "blue", "lora_path": "blue.safetensors"},
             {"name": "fog", "lora_path": "fog.safetensors"}])
        self.assertEqual(graph["3"]["inputs"]["model"], ["11", 0])
        self.assertEqual(graph["11"]["inputs"]["model"], ["10", 0])
        self.assertEqual(graph["6"]["inputs"]["clip"], ["11", 1])
        self.assertEqual(graph["11"]["inputs"]["strength_model"], 0.5)
        self.assertEqual(graph["5"]["inputs"]["width"], 832)
        self.assertEqual(graph["3"]["inputs"]["scheduler"], "karras")


if __name__ == "__main__":
    unittest.main()
