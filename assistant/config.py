"""Shared paths and project settings for the app and evaluation commands."""
import os
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "data" / "pdfs"
ENV_FILE = ROOT / ".env"
SETTINGS = {"OPENROUTER_API_KEY", "EMBED_A", "EMBED_B", "CHAT_MODEL",
            "VISION_MODEL", "VERIFY_MODEL", "GUARDRAIL_MODEL", "IMAGE_MODEL"}


def load_settings(path=ENV_FILE):
    """Read only this project's settings. Existing shell values take precedence."""
    if not path.is_file():
        return
    for key, value in dotenv_values(path, encoding="utf-8-sig", interpolate=False).items():
        if key in SETTINGS and value and value.strip():
            os.environ.setdefault(key, value.strip())
