"""A single scratch layout for hosted training and offline submission replay."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
DATA = WORK / "data"
GROUPS = WORK / "evaluation" / "groups.csv"
CHECKSUMS = ROOT / "src" / "evaluation" / "hashes.sha256"
RUBERT = WORK / "models" / "rubert-tiny2"
RETRIEVAL = WORK / "retrieval"
SERVICES = WORK / "services"
REVIEWS = WORK / "reviews"
INTENT = WORK / "intent"


def require_hosted():
    """Reject local training before any job is started."""
    if (
        not __debug__
        or sys.platform != "linux"
        or not (Path("/kaggle/working").is_dir() or Path("/content").is_dir())
    ):
        raise SystemExit("Use a private hosted Kaggle or Colab runtime with checks enabled.")
