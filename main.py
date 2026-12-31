"""Photo-Agent command line. Run from the project root."""
import argparse
import json
import os
from pathlib import Path

from agent.agent_core import AgentCore
from trainer.framing import MODES


def launch(agent, port):
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    from webui.app import create_app, LUXURY_CSS, LUXURY_THEME
    output = Path(agent.config["storage"]["outputs_dir"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    blocked = [str(Path(p).resolve()) for p in ("config", ".git", "skills", "models", "data/evaluations", "data/runtime",
                                               agent.db.db_path, agent.config["training"]["output_dir"])]
    app = create_app(agent)
    app.launch(server_name="127.0.0.1", server_port=port, share=False,
               css=LUXURY_CSS, theme=LUXURY_THEME,
               allowed_paths=[str(output)], blocked_paths=blocked)


def main():
    parser = argparse.ArgumentParser(description="Photo-Agent | 摄影风格训练数据准备")
    parser.add_argument("--mode", "-m", default="web",
                        choices=["web", "status", "scan", "train", "demo", "prepare"])
    parser.add_argument("--photo-dir", "-d", help="Folder of curated photos / 选片目录")
    parser.add_argument("--style", "-s", help="Style label / 风格名称")
    parser.add_argument("--framing", choices=list(MODES), default="center",
                        help="Square crop anchor for prepare, train or demo / 裁剪方向")
    parser.add_argument("--trigger", help="Optional trigger / 可选触发词")
    parser.add_argument("--port", "-p", type=int, default=7860)
    parser.add_argument("--no-memory", action="store_true", help="Skip local caption history")
    parser.add_argument("--reset-framing", action="store_true", help="Ignore remembered per-photo anchors")
    parser.add_argument("--no-duplicates", action="store_true", help="Skip similar photo hints")
    parser.add_argument("--captions", choices=["template", "local", "trigger"], default="template")
    parser.add_argument("--exposures", type=int, default=0, help="Target steps per image, 0 uses 12 per image, capped at 60–2000")
    args = parser.parse_args()
    options = dict(framing=args.framing, exposures=args.exposures, caption_mode=args.captions,
                   duplicates=not args.no_duplicates, overrides=not args.reset_framing)
    folder = Path(args.photo_dir).expanduser().resolve() if args.photo_dir else None
    os.chdir(Path(__file__).resolve().parent)
    agent = AgentCore()
    try:
        if args.mode == "web":
            return launch(agent, args.port)
        if args.mode == "status":
            print(json.dumps(agent.get_status(), ensure_ascii=False, indent=2))
            return
        if args.mode == "scan":
            from trainer.photo_scanner import PhotoScanner
            library = agent.config.get("photo_library", {})
            folder = folder or Path(library.get("path", "data/photos"))
            if not folder.is_dir():
                parser.error("Set --photo-dir to an existing folder / 请选择已有目录")
            scanner = PhotoScanner(agent.db)
            scanner.scan(str(folder), library.get("supported_formats"),
                         library.get("min_resolution"), library.get("scan_subfolders", True))
            print(json.dumps(scanner.get_style_summary(), ensure_ascii=False, indent=2))
            return
        if args.mode == "demo":
            from trainer.demo import run_demo
            result = run_demo(agent, **options)
        elif args.mode == "prepare":
            if not folder:
                parser.error("prepare requires --photo-dir / 请指定选片目录")
            result = agent.train_from_folder(str(folder), args.style, args.trigger, inherit=not args.no_memory, **options)
        else:
            if not args.style:
                parser.error("train prepares a catalog selection and requires --style")
            result = agent.train_skill_pipeline(args.style, trigger_word=args.trigger, inherit=not args.no_memory, **options)
        if "error" in result:
            parser.error(result["error"])
        print(json.dumps(result["report"], ensure_ascii=False, indent=2))
        print("Kit / 数据包:", result["run_dir"])
        print("Preparation only. No model trained. / 仅完成数据准备，尚未训练模型。")
    finally:
        agent.db.conn.close()


if __name__ == "__main__":
    main()
