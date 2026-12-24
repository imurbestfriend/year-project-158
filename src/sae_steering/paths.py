"""Project layout. Preserve existing, unmigrated workstation data on upgrade."""

import os
from pathlib import Path

EDA_NOTEBOOK = Path("research/eda/EDA.ipynb")
RESULTS = Path("research/experiments/results")


def tracking_root() -> Path:
    """Select the data checkout for the MLflow mirror and offline report."""
    root = Path(os.environ.get("STEERING_ROOT", Path(__file__).resolve().parents[2])).resolve()
    if not (root / "src/sae_steering").is_dir():
        raise ValueError("STEERING_ROOT must point to the project root")
    return root


def _storage(current: Path, legacy: Path) -> Path:
    for path in (current, legacy):
        if path.is_symlink() and not path.is_dir():
            raise RuntimeError(f"Broken storage link: {path}")
    if legacy.exists():
        if not current.exists():
            return legacy
        if not legacy.samefile(current):
            raise RuntimeError(f"Two storage directories exist: {current} and {legacy}")
    return current


def runs_dir(root: Path) -> Path:
    return _storage(root / ".local/runs", root / "runs")


def mlflow_dir(root: Path) -> Path:
    return _storage(root / ".local/mlflow", root / "runs/mlflow")


def artifacts_dir(root: Path) -> Path:
    return _storage(root / ".local/artifacts", root / "mlruns")


def backups_dir(root: Path) -> Path:
    return _storage(root / ".local/backups", root / "runs/backups")
