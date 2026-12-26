"""Environment-backed configuration; secrets are never included in status output."""
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
ENV_FILE = ROOT / ".env"
load_dotenv(dotenv_path=ENV_FILE, override=False)
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "models"))
STORAGE_BACKEND = (os.getenv("STORAGE_BACKEND", "local").strip().lower() or "local")
SNOWFLAKE = {k: os.getenv("SNOWFLAKE_" + k, "") for k in ("ACCOUNT", "USER", "PASSWORD", "WAREHOUSE", "DATABASE", "SCHEMA", "ROLE", "AUTHENTICATOR")}
CORTEX_ENABLED = os.getenv("CORTEX_ENABLED", "false").lower() == "true"
CORTEX_MODEL = os.getenv("CORTEX_MODEL", "mistral-large2")

def _usable_setting(value):
    normalized=(value or "").strip().lower()
    return bool(normalized) and not any(token in normalized for token in ("your_", "placeholder", "change_me", "changeme", "<", ">"))

def snowflake_configured():
    required=all(_usable_setting(SNOWFLAKE.get(k)) for k in ("ACCOUNT", "USER", "WAREHOUSE", "DATABASE", "SCHEMA"))
    auth=_usable_setting(SNOWFLAKE.get("PASSWORD")) or (SNOWFLAKE.get("AUTHENTICATOR","").strip().lower()=="externalbrowser")
    return required and auth

def snowflake_credentials_present():
    return any(_usable_setting(SNOWFLAKE.get(k)) for k in ("ACCOUNT", "USER", "PASSWORD")) or SNOWFLAKE.get("AUTHENTICATOR","").strip().lower()=="externalbrowser"
