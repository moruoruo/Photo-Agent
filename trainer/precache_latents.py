r"""Optional SDXL cache utility. Check compatibility with your sd-scripts version.

为什么需要这一步：kohya 的 latents 缓存路径不启用 attention slicing，
SDXL VAE 在 1024x1024 下的注意力块需要 >1GB 连续显存，显存不足时可能出现 OOM。
这里用 diffusers 的 sliced VAE 提前算好 npz，训练时 kohya 直接复用、跳过自身编码。

用法（必须用装了 torch/diffusers 的 kohya 解释器）：
    python trainer/precache_latents.py --data-dir "...\\1_my_style" \
        --checkpoint models/sd_xl_base_1.0.safetensors
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image


def cache_dir(data_dir: str, checkpoint: str, size: int = 1024, skip_existing: bool = True) -> int:
    names = sorted(
        f for f in os.listdir(data_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    )
    if skip_existing:
        names = [n for n in names if not os.path.exists(
            os.path.join(data_dir, os.path.splitext(n)[0] + f"_{size}x{size}_sdxl.npz"))]
    print(f"need caching: {len(names)}", flush=True)
    if not names:
        return 0

    print("loading VAE (fp32)...", flush=True)
    vae = AutoencoderKL.from_single_file(checkpoint, torch_dtype=torch.float32)
    vae.to("cuda").eval()
    vae.enable_slicing()
    vae.requires_grad_(False)

    torch.manual_seed(42)
    t0 = time.time()
    for i, name in enumerate(names, 1):
        stem = os.path.splitext(name)[0]
        npz_path = os.path.join(data_dir, f"{stem}_{size}x{size}_sdxl.npz")
        im = Image.open(os.path.join(data_dir, name)).convert("RGB")
        if im.size != (size, size):
            im = im.resize((size, size), Image.LANCZOS)
        arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to("cuda", dtype=torch.float32)
        with torch.no_grad():
            lat = vae.encode(t).latent_dist.sample()
        lat = lat[0].float().cpu().numpy()
        h, w = lat.shape[-2], lat.shape[-1]
        np.savez(npz_path, **{
            f"latents_{h}x{w}": lat,
            f"original_size_{h}x{w}": np.array([size, size]),
            f"crop_ltrb_{h}x{w}": np.array([0, 0, 0, 0]),
        })
        if i % 100 == 0 or i == len(names):
            el = time.time() - t0
            print(f"  {i}/{len(names)}  {el:.0f}s  {i/max(el,1e-9):.1f} img/s", flush=True)
    return len(names)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="kohya 的 {repeat}_{style} 图片目录")
    ap.add_argument("--checkpoint", default="models/sd_xl_base_1.0.safetensors")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--force", action="store_true", help="忽略已存在的 npz，全部重算")
    args = ap.parse_args()
    if not os.path.isdir(args.data_dir):
        print(f"数据目录不存在: {args.data_dir}")
        return 1
    cache_dir(args.data_dir, args.checkpoint, args.size, skip_existing=not args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
