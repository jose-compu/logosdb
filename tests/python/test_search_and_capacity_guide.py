import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_search_and_capacity_guide_runs():
    script = ROOT / "examples" / "search_and_capacity.py"
    subprocess.run([sys.executable, str(script)], check=True, cwd=str(ROOT))