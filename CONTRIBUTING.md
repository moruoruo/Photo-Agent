# Contributing · 参与贡献

A useful first contribution is a small reproduction that works without private photos or GPU access.

1. Use Python 3.12 and `python -m pip install -r requirements-core.txt`.
2. Run `python main.py --mode demo` and `python -m unittest discover -s tests -v`.
3. For UI changes install `requirements.txt`, run `python main.py`, try the demo and inspect the gallery and report.
4. Add a focused regression test. For a new trainer, document the expected file layout and separate export tests from hardware tests.
5. Check `git diff --cached --name-only` and `git diff --cached --check`. Include synthetic inputs only.

Areas where feedback helps most include unusual aspect ratios, filename collisions, Windows paths, caption editing and alternate trainer integrations. State the Python and trainer versions you actually tested. Do not upload model weights or the full contents of a training kit.

欢迎用合成样本复现问题，特别是裁剪构图、同名文件、Windows 路径、标注复核和训练器接入。请注明实际验证的环境，区分数据准备和 GPU 训练。提交前检查暂存内容，避免上传原片、密钥、权重及私人路径。
