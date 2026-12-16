"""Refresh the standalone notebook from src without reading data or running a model."""

import ast
import base64
import hashlib
import json
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "automatic.ipynb"
GROUP_DIGEST = "bfda4c7b40445abdaea3bdad4507295cc46b0a9e5d24804ee1b59b67ff157455"
CLOUD_PACKAGES = ("evaluation", "features", "models", "preprocessing", "retrieval", "training")


def sources():
    files = [
        ROOT / "src" / name for name in ("__init__.py", "paths.py", "evaluation/hashes.sha256")
    ]
    for package in CLOUD_PACKAGES:
        files.extend(sorted((ROOT / "src" / package).glob("*.py")))
    return {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8") for p in files}


def assignment(notebook, cell_id, name):
    """Read a single constant assignment without executing notebook code."""
    (cell,) = (c for c in notebook["cells"] if c["id"] == cell_id)
    (node,) = ast.parse("".join(cell["source"])).body
    if not isinstance(node, ast.Assign) or len(node.targets) != 1 or node.targets[0].id != name:
        raise ValueError(f"Unexpected assignment in {cell_id}")
    return ast.literal_eval(node.value)


def split_metadata(notebook):
    payload = assignment(notebook, "groups", "groups_b64")
    raw = zlib.decompress(base64.b64decode(payload, validate=True))
    if hashlib.sha256(raw).hexdigest() != GROUP_DIGEST:
        raise ValueError("Group assignments have changed")
    return json.loads(raw)


def refresh(notebook):
    split_metadata(notebook)
    (cell,) = (c for c in notebook["cells"] if c["id"] == "sources")
    code = (
        "#@title Исходники автоматической модели\nfiles = "
        + json.dumps(sources(), ensure_ascii=False, indent=4)
        + "\n"
    )
    cell["source"] = code.splitlines(keepends=True)
    for c in notebook["cells"]:
        if c["cell_type"] == "code":
            c["execution_count"] = None
            c["outputs"] = []
    return notebook


if __name__ == "__main__":
    result = refresh(json.loads(NOTEBOOK.read_text(encoding="utf-8")))
    NOTEBOOK.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Updated {NOTEBOOK.name} from {len(sources())} files")
