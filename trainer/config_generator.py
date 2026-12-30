"""Kohya sd-scripts configuration export. Review the TOML for your trainer version."""
import os
import toml
from typing import Literal


class ConfigGenerator:
    """生成 Kohya_ss 训练配置文件"""

    def __init__(self, gpu_vram: int = 8, checkpoint: str = ""):
        self.checkpoint = checkpoint or "models/sd_xl_base_1.0.safetensors"
        self.gpu_vram = gpu_vram  # GB

    def generate(self, style_name: str, trigger_word: str,
                 train_data_dir: str, output_dir: str,
                 model_type: Literal["SDXL", "FLUX"] = "SDXL",
                 resolution: int = 1024,
                 train_steps: int = 2000,
                 learning_rate: float = 1e-4, bucket: bool = False) -> str:
        """
        生成 Kohya_ss 训练配置
        Args:
            train_data_dir: {repeat}_{style} 的父目录（kohya 要求）
        返回配置文件路径
        """
        config = {}

        if model_type == "FLUX":
            config["pretrained_model_name_or_path"] = "black-forest-labs/FLUX.1-dev"
        else:
            config["pretrained_model_name_or_path"] = os.path.abspath(self.checkpoint)

        # 输出
        config["output_dir"] = os.path.abspath(output_dir)
        config["output_name"] = f"{style_name}_lora"
        config["save_model_as"] = "safetensors"
        config["save_precision"] = "bf16"
        config["save_every_n_steps"] = 500
        config["seed"] = 42

        # 数据集
        config["train_data_dir"] = os.path.abspath(train_data_dir)
        config["caption_extension"] = ".txt"
        config["resolution"] = str(resolution)
        config["enable_bucket"] = bucket
        if bucket:
            config.update(bucket_no_upscale=True, bucket_reso_steps=64,
                          min_bucket_reso=256, max_bucket_reso=1536)
        config["shuffle_caption"] = False      # 与 cache_text_encoder_outputs 互斥；且 caption 统一
        config["keep_tokens"] = 1

        # 训练参数
        config["train_batch_size"] = 1
        config["learning_rate"] = learning_rate
        config["max_train_steps"] = train_steps
        config["lr_scheduler"] = "cosine_with_restarts"
        config["lr_scheduler_num_cycles"] = 3
        config["lr_warmup_steps"] = min(100, train_steps // 10)
        config["optimizer_type"] = "AdamW"

        # Memory settings, verify against the training GPU.
        config["gradient_checkpointing"] = True
        config["cache_latents"] = True
        config["cache_latents_to_disk"] = True
        config["cache_text_encoder_outputs"] = True
        config["no_half_vae"] = True
        config["mixed_precision"] = "bf16"
        config["sdpa"] = True
        config["no_token_padding"] = True
        config["max_data_loader_n_workers"] = 2

        # LoRA
        config["network_module"] = "networks.lora_flux" if model_type == "FLUX" else "networks.lora"
        config["network_dim"] = 32
        config["network_alpha"] = 16
        config["network_train_unet_only"] = True

        if model_type == "FLUX":
            config["block_swap"] = True

        config_path = os.path.join(
            os.path.dirname(os.path.abspath(train_data_dir)),
            f"train_{style_name}.toml"
        )
        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        with open(config_path, "w", encoding="utf-8") as f:
            toml.dump(config, f)

        print(f"配置文件已生成: {config_path}")
        return config_path

    def generate_training_command(self, config_path: str,
                                   kohya_ss_path: str = "tools/kohya_ss",
                                   model_type: Literal["SDXL", "FLUX"] = "SDXL",
                                   image_dir: str = "",
                                   style_dir: str = "") -> str:
        """Return a Windows cmd.exe command. The trainer handles its own cache."""
        script = "sdxl_train_network.py" if model_type == "SDXL" else "flux_train_network.py"
        root = os.path.abspath(kohya_ss_path)
        python = os.path.join(root, "venv", "Scripts", "python.exe")
        scripts = os.path.join(root, "sd-scripts")
        return f'cd /d "{scripts}" && "{python}" "{script}" --config_file="{os.path.abspath(config_path)}"'
