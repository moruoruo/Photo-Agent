"""
简易日志配置
"""
import logging
import sys


def setup_logging(level=logging.INFO):
    """配置全局日志"""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(
        "[%(levelname)s] %(name)s: %(message)s"
    ))
    root = logging.getLogger("photo_agent")
    root.setLevel(level)
    root.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"photo_agent.{name}")
