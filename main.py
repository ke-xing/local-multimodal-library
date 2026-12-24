"""Run the assignment two CLI from the repository root."""
import runpy
import sys
from pathlib import Path


if __name__ == "__main__":
    project = Path(__file__).resolve().parent / "作业二"
    sys.path.insert(0, str(project))
    runpy.run_path(str(project / "main.py"), run_name="__main__")
