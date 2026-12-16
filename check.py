"""Offline release checks. No external dependencies, data or model calls."""

import ast
import json
import re
import sys
from pathlib import Path

from build_notebook import NOTEBOOK, ROOT, assignment, sources, split_metadata
from src.training.prepare import expected_hashes
from src.training.run import STAGES


def check_sources(files):
    """Check packaged imports without having to import PyTorch or train a model."""
    modules = {
        name.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
        for name in files
        if name.endswith(".py")
    }
    for name, source in files.items():
        if not name.endswith(".py"):
            continue
        tree = ast.parse(source, filename=name)
        compile(tree, name, "exec")
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    raise ValueError(f"{name} needs an absolute package import")
                dependencies = [node.module]
                if (node.module.replace(".", "/") + "/__init__.py") in files:
                    dependencies.extend(f"{node.module}.{item.name}" for item in node.names)
            elif isinstance(node, ast.Import):
                dependencies = [item.name for item in node.names]
            else:
                continue
            for dep in dependencies:
                base = dep.split(".")[0]
                if base == "src" and dep not in modules:
                    raise ValueError(f"Missing packaged module {dep} in {name}")
                if base not in sys.stdlib_module_names and base not in {
                    "src",
                    "build_notebook",
                    "numpy",
                    "torch",
                    "sklearn",
                    "scipy",
                    "catboost",
                    "transformers",
                    "huggingface_hub",
                    "safetensors",
                }:
                    raise ValueError(f"Undeclared dependency {dep} in {name}")
    return modules


def check():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    ids = set()
    for cell in notebook["cells"]:
        key = cell["id"]
        if key in ids or cell.get("outputs") or cell.get("execution_count") is not None:
            raise ValueError(f"Duplicate ID or saved output in notebook cell {key}")
        ids.add(key)
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), key, "exec")

    groups = split_metadata(notebook)
    embedded = assignment(notebook, "sources", "files")
    if embedded != sources():
        raise ValueError("Notebook sources differ from src. Run python build_notebook.py")
    cloud = check_sources(embedded)
    for module, *_ in [("src.training.prepare",), ("src.training.run",), *STAGES]:
        if module not in cloud:
            raise ValueError(f"Missing notebook stage {module}")

    scripts = [*ROOT.glob("*.py"), *(ROOT / "src").rglob("*.py"), *(ROOT / "tests").glob("*.py")]
    check_sources({p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8") for p in scripts})
    for document in ROOT.glob("*.md"):
        for link in re.findall(r"\]\(([^)]+)\)", document.read_text(encoding="utf-8")):
            if link.startswith(("https://", "#")):
                continue
            path = (ROOT / link.split("#")[0]).resolve()
            if not path.is_relative_to(ROOT) or not path.exists():
                raise ValueError(f"Broken link in {document.name}: {link}")

    manifest = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
    for name, digest in manifest.items():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Invalid archive path")
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("Invalid checksum")
    for name, digest in expected_hashes().items():
        if name.startswith("data/") and manifest.get(name) != digest:
            raise ValueError(f"Input mismatch for {name}")
    print(
        f"OK · {len(embedded)} notebook files · {len(groups)} split records · "
        f"{len(manifest)} private input hashes"
    )


if __name__ == "__main__":
    check()
