"""
env.py - read the local .env file (API keys, lab addresses) into os.environ, standard library only.

config.py calls load_env() before it reads the lab addresses, so every module sees the .env values.
.env stays local (it is in .gitignore); .env.example lists the names without values.
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parent / ".env"     # the project root


def read_env(path: str | Path = ENV_FILE) -> dict[str, str]:
    """The KEY=value lines of the .env file (the first of a repeated key counts); {} without a file."""
    path, values = Path(path), {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values.setdefault(key.strip(), value.strip().strip("'\""))
    return values


def load_env(path: str | Path = ENV_FILE) -> None:
    """Put the values of the .env file into os.environ (keys already set win). No file: do nothing."""
    for key, value in read_env(path).items():
        os.environ.setdefault(key, value)


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        env = Path(folder) / ".env"
        env.write_text("# test file, 20 °C\n\nENV_TEST_A=plain\nENV_TEST_B = \"quoted value\"\nENV_TEST_C='kept'\nENV_TEST_D=20 °C\n",
                       encoding="utf-8")
        read_text = Path.read_text              # as on Windows, where a file read without an encoding is taken as cp1252
        Path.read_text = lambda self, encoding=None, errors=None: read_text(self, encoding or "cp1252", errors)
        try:
            assert read_env(env)["ENV_TEST_D"] == "20 °C", "read as UTF-8 on every computer"
        finally:
            Path.read_text = read_text
        os.environ["ENV_TEST_C"] = "already set"
        load_env(env)
        assert os.environ["ENV_TEST_A"] == "plain" and os.environ["ENV_TEST_B"] == "quoted value"
        assert os.environ["ENV_TEST_C"] == "already set"
        load_env(Path(folder) / "missing.env")
        for name in ("ENV_TEST_A", "ENV_TEST_B", "ENV_TEST_C"):
            del os.environ[name]
    print("load_env: reads KEY=value, skips comments and empty lines, strips quotes, keeps set keys: ok")
    load_env()
    for name in ("BOX_URL", "ROOM_URL"):
        print(f"{name}: {'set' if os.environ.get(name) else 'not set (fill in .env, see .env.example)'}")
