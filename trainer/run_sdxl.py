"""Explicit, local SDXL handoff. The default action checks a trusted kit."""
import argparse
import json
from pathlib import Path
import subprocess
import time

import toml
import yaml

from .config_generator import trainer_paths
from .memory import fingerprint, safe
from .review import _write


def checkpoint_info(path):
    """Read only the bounded safetensors JSON header. No weight loading."""
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 1 <= size <= min(16_777_216, path.stat().st_size - 8):
            raise ValueError(f"Invalid weight header / 权重头无效 {path.name}")
        header = json.loads(stream.read(size))
    data = header.get("__metadata__", {})
    step = data.get("ss_steps")
    return dict(file=path.name, step=int(step) if str(step).isdigit() else None,
                base=data.get("ss_base_model_version"), bytes=path.stat().st_size)


def inspect_kit(kit, kohya):
    kit = kit.resolve()
    report = json.loads(safe(kit / "report.json").read_text("utf-8"))
    if report["model"] != "SDXL" or report["stage"] != "prepared":
        raise ValueError("A prepared SDXL kit is required")
    configs = list(kit.glob("train_*.toml"))
    if len(configs) != 1:
        raise ValueError("Expected one training config")
    config = toml.load(str(safe(configs[0])))
    folder = safe(kit / "kohya_format")
    if Path(config["train_data_dir"]).resolve() != folder or Path(config["output_dir"]).resolve() != kit / "output":
        raise ValueError("Kit moved / 请重新导出或修正训练包路径")
    python, script = trainer_paths(kohya, "SDXL")
    model = Path(config["pretrained_model_name_or_path"])
    missing = [p.name for p in (python, script, model) if not p.is_file()]
    files = sorted(folder.glob("*/*.jpg"))
    if not files or len(files) != report["pairs"]:
        raise ValueError("Image count changed / 图片数量不符")
    manifest = {}
    for jpg in files:
        txt = safe(jpg.with_suffix(".txt"))
        if not txt.read_text("utf-8-sig").strip():
            raise ValueError(f"Empty caption / 空标注 {txt.name}")
        manifest[jpg.stem] = [fingerprint(safe(jpg)), fingerprint(txt)]
    if len(manifest) != len(files) or len(list(folder.glob("*/*.txt"))) != len(files):
        raise ValueError("Ambiguous dataset / 图文编号不匹配")
    details = dict(missing=missing, images=manifest, checkpoint=model.name,
                   steps=config["max_train_steps"], interval=config["save_every_n_steps"],
                   config_hash=fingerprint(configs[0]), script_hash=fingerprint(script) if script.is_file() else None)
    return details, python, script, config


def run(kit, kohya, execute=False, smoke=False):
    kit = kit.resolve()
    info, python, script, config = inspect_kit(kit, kohya)
    print(json.dumps({**info, "images": len(info["images"])}, ensure_ascii=False, indent=2))
    if info["missing"]:
        raise ValueError("Missing dependencies / 请先配置训练环境及底模")
    if not execute:
        print("File checks passed / 文件检查通过。未启动训练。")
        return
    probe = subprocess.run([str(python), "-c",
        "import torch,transformers,accelerate; print(torch.cuda.get_device_name(0)); "
        "print(torch.__version__); raise SystemExit(0 if torch.cuda.is_bf16_supported() else 1)"],
        capture_output=True, text=True, timeout=90)
    if probe.returncode:
        raise ValueError("Check CUDA, bf16, Accelerate and Transformers in your trainer environment")
    out = safe(kit / ("smoke_output" if smoke else "output"))
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Output already exists / 请保留旧结果并新建训练包")
    if smoke:
        config.update(max_train_steps=6, save_every_n_steps=2, lr_warmup_steps=0)
    config["output_dir"] = str(out)
    info.update(device=probe.stdout.splitlines(), smoke=smoke, steps=config["max_train_steps"],
                interval=config["save_every_n_steps"])
    path = out / "used.toml"
    _write(path, toml.dumps(config))
    start = time.monotonic()
    result = subprocess.run([str(python), str(script), f"--config_file={path}"], cwd=script.parent)
    info.update(seconds=round(time.monotonic()-start, 1), returncode=result.returncode, weights=[])
    try:
        info["weights"] = [checkpoint_info(file) for file in sorted(out.glob("*.safetensors"))]
        actual = {w["step"] for w in info["weights"]}
        expected = {*range(info["interval"], info["steps"], info["interval"]), info["steps"]}
        info["unverified_steps"] = sorted(expected - actual)
    finally:
        _write(out / "training.json", json.dumps(info, indent=2, ensure_ascii=False))
    result.check_returncode()
    if not info["weights"]:
        raise ValueError("No weights produced / 训练器未输出权重")
    print("Checkpoints / 权重", info["weights"], "Unverified / 未核实步数", info["unverified_steps"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("--kohya", type=Path)
    parser.add_argument("--execute", action="store_true", help="Launch the trusted external trainer")
    parser.add_argument("--smoke", action="store_true", help="Use six steps in a separate output directory")
    args = parser.parse_args()
    root = args.kohya
    if root is None:
        cfg = Path("config/config.yaml")
        if not cfg.is_file():
            cfg = Path("config/config.example.yaml")
        root = Path(yaml.safe_load(cfg.read_text("utf-8"))["training"]["kohya_ss_path"])
    try:
        run(args.kit, root, args.execute, args.smoke)
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(1, str(exc) + "\n")
