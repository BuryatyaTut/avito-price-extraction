"""Restore the original, label-free group assignments in a fresh workspace."""

import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

from src.models.rubert import REPOSITORY, REVISION, SHA256, verify_model
from src.paths import CHECKSUMS, DATA, GROUPS, RUBERT, WORK, require_hosted


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def expected_hashes():
    records = (line.split("  ", 1) for line in CHECKSUMS.read_text().splitlines())
    return {name: checksum for checksum, name in records}


def verify_data():
    for name, expected in expected_hashes().items():
        if digest(WORK / name) != expected:
            raise ValueError(f"Unexpected data or grouping for {name}")


def prepare_data(input_root, split_metadata):
    """Match by file hash before using the original CSV order to attach group IDs."""
    hashes = expected_hashes()
    DATA.mkdir(parents=True, exist_ok=False)
    GROUPS.parent.mkdir(parents=True, exist_ok=True)
    metadata = iter(split_metadata)
    with GROUPS.open("x", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["source", "row", "chat_id", "group", "part", "fold", "exposed"])
        for split in ("train", "val", "test"):
            name = split + ".csv"
            expected = hashes["data/" + name]
            source = next(
                (p for p in input_root.rglob(name) if p.is_file() and digest(p) == expected), None
            )
            if source is None:
                raise ValueError(f"Missing original {name} or checksum mismatch")
            shutil.copyfile(source, DATA / name)
            with (DATA / name).open(encoding="utf-8-sig", newline="") as stream:
                for i, row in enumerate(csv.DictReader(stream)):
                    group = next(metadata, None)
                    if group is None or len(group) != 4:
                        raise ValueError(f"Missing grouping for {split} row {i}")
                    writer.writerow([split, i, row["chat_id"], *group])
    if next(metadata, None) is not None:
        raise ValueError("Unexpected trailing groups")
    verify_data()


def main():
    require_hosted()
    from huggingface_hub import snapshot_download

    input_root, metadata_file = map(Path, sys.argv[1:])
    prepare_data(input_root, json.loads(metadata_file.read_text(encoding="utf-8")))
    snapshot_download(
        REPOSITORY,
        revision=REVISION,
        local_dir=RUBERT,
        allow_patterns=[*SHA256, "tokenizer.json"],
    )
    verify_model()
    print("Verified original CSVs, group assignments and model files.")


if __name__ == "__main__":
    main()
