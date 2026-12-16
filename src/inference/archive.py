"""Stage verified data from a portable archive or a directory of saved runs."""

import re
import shutil
from collections import defaultdict
from hashlib import file_digest
from pathlib import Path


def _location(name: str) -> tuple[str, Path]:
    """Return the source group and its fixed path within one saved run."""
    if name in {"data/train.csv", "data/val.csv", "data/test.csv"}:
        return "data", Path(name)
    if name == "previous/answer.csv":
        return "previous", Path("answer.csv")
    if re.fullmatch(r"reviews/packets/((base|index)\.json|(tasks|second)\.jsonl)", name):
        return "reviews", Path(".cache") / Path(name).name
    if re.fullmatch(r"reviews/votes2?/[a-z]\.json", name):
        return "reviews", Path(name).relative_to("reviews")
    if re.fullmatch(r"(chronology|evidence|intent|retrieval)/[\w-]+\.(csv|json|txt)", name):
        return "analysis", Path("experiments") / name
    if name in {
        "models/tiny808_-1/pred.csv",
        "predictions/experimental_base.csv",
        "reports/original/answer.csv",
    }:
        return "analysis", Path(name)
    raise ValueError(f"Unexpected archive path {name!r}")


def _safe(root: Path, relative: Path) -> bool:
    """Never follow a symlink in a source or destination path."""
    for part in relative.parts:
        root = root / part
        if root.is_symlink():
            return False
    return True


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _sources(archive: Path, inputs: dict[str, str]) -> dict[str, Path]:
    groups = defaultdict(dict)
    for name, digest in inputs.items():
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid checksum for {name}")
        group, relative = _location(name)
        groups[group][name] = relative

    # A portable archive must be complete. Never repair it from adjacent runs.
    folders = {archive / Path(name).parts[0] for name in inputs}
    if any(p.is_symlink() or p.exists() for p in folders):
        sources = {name: Path(name) for name in inputs}
        for name, relative in sources.items():
            if not _safe(archive, relative):
                raise ValueError(f"Unexpected symlink for {name}")
            if not (archive / relative).is_file():
                raise FileNotFoundError(f"Missing private input {name}")
            if _sha256(archive / relative) != inputs[name]:
                raise ValueError(f"Input checksum mismatch for {name}")
        return sources

    runs = [
        p
        for p in sorted(archive.iterdir())
        if not p.name.startswith(".") and not p.is_symlink() and p.is_dir()
    ]
    sources = {}
    for group, paths in groups.items():
        # All files in a group must come from the same directory. Identical
        # copies are interchangeable because every file is pinned by digest.
        for run in runs:
            if not all(_safe(run, p) and (run / p).is_file() for p in paths.values()):
                continue
            if all(_sha256(run / p) == inputs[name] for name, p in paths.items()):
                sources.update({name: Path(run.name) / p for name, p in paths.items()})
                break
        else:
            raise FileNotFoundError(f"No complete, verified archive group for {group}")
    return sources


def stage_inputs(archive: Path, work: Path, inputs: dict[str, str]) -> None:
    """Copy only manifest files into a fresh private workspace, checking every copy."""
    if not inputs or archive.is_symlink() or work.is_symlink():
        raise ValueError("Expected a nonempty manifest and real directories")
    sources = _sources(archive, inputs)
    for name, relative in sources.items():
        if not _safe(archive, relative) or not _safe(work, Path(name)):
            raise ValueError(f"Unexpected symlink for {name}")
        target = work / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with (archive / relative).open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        if _sha256(target) != inputs[name]:
            raise ValueError(f"Input checksum mismatch for {name}")
