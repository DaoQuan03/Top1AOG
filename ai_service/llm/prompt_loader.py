"""Nạp cấu hình và prompt từ file, dùng chung khi train/eval/chạy ứng dụng."""
import json
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv
from jinja2 import Environment, StrictUndefined

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")
JINJA = Environment(undefined=StrictUndefined, autoescape=False)
JINJA.policies["json.dumps_kwargs"] = {"sort_keys": True, "ensure_ascii": False, "separators": (",", ":")}


def resolve_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_yaml(path):
    with resolve_path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def load_policies():
    return load_yaml(os.getenv("POLICIES_PATH", "configs/policies.yaml"))


def load_tools():
    path = resolve_path(os.getenv("TOOLS_REGISTRY_PATH", "configs/tools_registry.json"))
    return json.loads(path.read_text(encoding="utf-8"))


def render_prompt(name, **values):
    directory = resolve_path(os.getenv("PROMPTS_DIR", "configs/prompts"))
    template = load_yaml(directory / f"{name}.yaml")["template"]
    return JINJA.from_string(template).render(**values)


def response_text(key, **values):
    directory = resolve_path(os.getenv("PROMPTS_DIR", "configs/prompts"))
    template = load_yaml(directory / "responses.yaml")[key]
    return JINJA.from_string(template).render(**values)
