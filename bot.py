"""Root entry point for the Wakaba Mutsumi instance."""
import os
from pathlib import Path
import runpy

if __name__ == "__main__":
    instance = Path(__file__).resolve().parent / "QQBot"
    os.chdir(instance)
    runpy.run_path(str(instance / "bot.py"), run_name="__main__")
