"""Recreate the reviewed Stepik submission without training or network access."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from src.inference.archive import stage_inputs
from src.inference.finalize import SUBMISSION_DIGEST
from src.paths import ROOT


def replay(archive):
    inputs = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp)
        work = project / "work"
        stage_inputs(archive, work, inputs)
        # Import only the repository's own source in a fresh standard-library process.
        for source in (ROOT / "src").rglob("*.py"):
            target = project / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        subprocess.run(
            [sys.executable, "-B", "-E", "-S", "-m", "src.inference.finalize"],
            cwd=project,
            check=True,
        )
        result = (work / "answer.csv").read_bytes()
        if hashlib.sha256(result).hexdigest() != SUBMISSION_DIGEST:
            raise ValueError("The reviewed release differs from the original submission")

    output = ROOT / "private" / "answer.csv"
    output.parent.mkdir(exist_ok=True)
    if output.exists():
        if output.read_bytes() != result:
            raise FileExistsError("Refusing to overwrite an unrelated answer.csv")
    else:
        with output.open("xb") as stream:
            stream.write(result)
    print(f"Verified final submission · {output} · SHA-256 {SUBMISSION_DIGEST}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Root of the verified private data archive")
    replay(parser.parse_args().archive)
