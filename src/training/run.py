"""Train the automatic solution in a private hosted notebook."""

import csv
import os
import subprocess
import sys
from math import isclose

from src.evaluation.verify import verify
from src.models.rubert import verify_model
from src.paths import DATA, RETRIEVAL, ROOT, SERVICES, WORK, require_hosted
from src.training.prepare import verify_data

# Isolate each stage to release memory and avoid sharing mutable training state.
STAGES = (
    ("src.preprocessing.pack",),
    ("src.retrieval.data",),
    ("src.retrieval.retrieve",),
    ("src.retrieval.dialogue",),
    ("src.retrieval.fit",),
    ("src.models.service_expert",),
    ("src.training.reader",),
    *(("src.training.reader", "--fold", str(k)) for k in range(4)),
    ("src.training.reader", "--reload"),
    ("src.models.ranker",),
)


def verify_reload(folder):
    """Require the restored reader to keep its decisions and numeric scores."""
    with (
        (folder / "pred.csv").open(newline="", encoding="utf-8") as original,
        (folder / "replay.csv").open(newline="", encoding="utf-8") as replay,
    ):
        pairs = zip(csv.DictReader(original), csv.DictReader(replay), strict=True)
        seen = set()
        for count, (first, second) in enumerate(pairs, 1):
            key = first["source"], first["row"]
            if key in seen:
                raise ValueError(f"Duplicate reader prediction at row {count}")
            seen.add(key)
            same_text = all(first[k] == second[k] for k in ("source", "row", "pred", "best"))
            same_scores = all(
                0 <= float(first[k]) <= 1
                and 0 <= float(second[k]) <= 1
                and isclose(float(first[k]), float(second[k]), rel_tol=1e-5, abs_tol=1e-6)
                for k in ("score", "p_none")
            )
            if not (same_text and same_scores):
                raise ValueError(f"Reader checkpoint changed prediction at row {count}")
        if not seen:
            raise ValueError("Empty reader output")


def main():
    require_hosted()
    verify_data()
    verify_model()
    for folder in (RETRIEVAL, SERVICES, WORK / "predictions"):
        folder.mkdir(exist_ok=False)
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="3",
        MKL_NUM_THREADS="3",
    )
    for module, *args in STAGES:
        print(module, *args, flush=True)
        stage_env = env.copy()
        if module == "src.models.service_expert":
            for key in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            ):
                stage_env[key] = "2"
        subprocess.run(
            [sys.executable, "-B", "-m", module, *args], cwd=ROOT, env=stage_env, check=True
        )
        if "--reload" in args:
            verify_reload(WORK / "models/tiny808_-1")
    counts, digest = verify(WORK / "predictions/automatic.csv", DATA / "test.csv")
    print("Verified automatic predictions", counts, digest)


if __name__ == "__main__":
    main()
