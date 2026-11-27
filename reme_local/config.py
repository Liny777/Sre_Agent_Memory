import os
from pathlib import Path


def secret_from_env(name: str) -> str:
    value = os.environ.get(name, "")
    secret_file = os.environ.get(f"{name}_FILE")
    if not secret_file:
        return value
    if value:
        raise ValueError(f"Set only one of {name} and {name}_FILE")
    try:
        return Path(secret_file).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"Cannot read {name}_FILE") from exc
