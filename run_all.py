"""Rebuild the whole project from the raw files.

    python run_all.py                 # every stage, in order
    python run_all.py effect figures  # selected stages only

Stages: bronze, silver, test, report, gold, effect, forecast, projection, figures,
        dashboard_data, notebooks
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import effect_model  # noqa: E402
import export_dashboard_data  # noqa: E402
import figures  # noqa: E402
import forecast  # noqa: E402
import gold  # noqa: E402
import ingest_bronze  # noqa: E402
import projection  # noqa: E402
import quality_report  # noqa: E402
import silver  # noqa: E402


def run_tests() -> None:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")], cwd=ROOT)
    if r.returncode:
        sys.exit("data tests failed")


def notebooks() -> None:
    subprocess.run([sys.executable, str(ROOT / "src" / "build_notebooks.py")], check=True, cwd=ROOT)


STAGES = {
    "bronze": ingest_bronze.ingest, "silver": silver.build, "gold": gold.build,
    "test": run_tests, "report": quality_report.build, "effect": effect_model.run,
    "forecast": forecast.run, "projection": projection.run, "figures": figures.build,
    "dashboard_data": export_dashboard_data.run, "notebooks": notebooks,
}
ORDER = ["bronze", "silver", "gold", "test", "report", "effect", "forecast", "projection",
         "figures", "dashboard_data", "notebooks"]

if __name__ == "__main__":
    for name in (sys.argv[1:] or ORDER):
        STAGES[name]()
