import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / "config.env"

def load_env():
    if load_dotenv is not None:
        load_dotenv(ENV_FILE) if ENV_FILE.exists() else load_dotenv()


load_env()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")


