"""Synthetic archive fixtures. No project data or model packages are needed."""

import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from src.inference.archive import stage_inputs


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.archive = self.root / "private archive"
        self.archive.mkdir()
        self.work = self.root / "workspace"
        self.inputs = {}

    def add(self, name, source=None):
        data = name.encode()
        path = self.archive / (source or name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        self.inputs[name] = sha256(data).hexdigest()
        return path

    def check_staged(self):
        stage_inputs(self.archive, self.work, self.inputs)
        files = {
            str(p.relative_to(self.work)): p.read_bytes()
            for p in self.work.rglob("*")
            if p.is_file()
        }
        self.assertEqual(files, {name: name.encode() for name in self.inputs})

    def test_portable_layout(self):
        self.add("data/test.csv")
        self.add("reviews/packets/tasks.jsonl")
        self.add("intent/svc.csv")
        (self.archive / "unrelated.txt").write_text("leave out")
        self.check_staged()

    def test_saved_runs_with_duplicates_and_a_different_answer(self):
        self.add("data/test.csv", "dataset/data/test.csv")
        self.add("previous/answer.csv", "a/answer.csv").write_bytes(b"other")
        self.add("previous/answer.csv", "b/answer.csv")
        self.add("previous/answer.csv", "c/answer.csv")
        self.add("reviews/packets/base.json", "judgments/.cache/base.json")
        self.add("reviews/votes/a.json", "judgments/votes/a.json")
        self.add("reviews/votes2/a.json", "judgments/votes2/a.json")
        self.add("intent/Realty.json", "combined/experiments/intent/Realty.json")
        self.add("retrieval/hybrid.csv", "combined/experiments/retrieval/hybrid.csv")
        self.add("models/tiny808_-1/pred.csv", "combined/models/tiny808_-1/pred.csv")
        self.check_staged()

    def test_does_not_mix_partial_runs(self):
        self.add("reviews/packets/index.json", "a/.cache/index.json")
        self.add("reviews/votes/b.json", "b/votes/b.json")
        with self.assertRaises(FileNotFoundError):
            stage_inputs(self.archive, self.work, self.inputs)

    def test_does_not_search_deeper_than_one_level(self):
        self.add("previous/answer.csv", "unrelated/subfolder/answer.csv")
        with self.assertRaises(FileNotFoundError):
            stage_inputs(self.archive, self.work, self.inputs)

    def test_corrupt_portable_input_is_not_replaced_from_another_run(self):
        self.add("data/test.csv", "other/data/test.csv")
        self.add("data/test.csv").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            stage_inputs(self.archive, self.work, self.inputs)

    def test_invalid_manifest(self):
        for key in (
            "../data/test.csv",
            "/data/test.csv",
            "intent/../file.csv",
            "intent/code.py",
            "intent/PLAN.md",
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                stage_inputs(self.archive, self.work, {key: "0" * 64})
        with self.assertRaises(ValueError):
            stage_inputs(self.archive, self.work, {"data/test.csv": "invalid"})

    def test_symlink_cannot_escape_source_or_destination(self):
        data = self.add("data/test.csv").parent
        external = data.rename(self.root / "external")
        data.symlink_to(external, target_is_directory=True)
        with self.assertRaises(ValueError):
            stage_inputs(self.archive, self.work, self.inputs)
        data.unlink()
        external.rename(data)
        self.work.mkdir(exist_ok=True)
        (self.work / "data").symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError):
            stage_inputs(self.archive, self.work, self.inputs)
        self.assertFalse((self.root / "test.csv").exists())

    def test_preserve_existing_output(self):
        self.add("previous/answer.csv")
        protected = self.work / "previous" / "answer.csv"
        protected.parent.mkdir(parents=True)
        protected.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            stage_inputs(self.archive, self.work, self.inputs)
        self.assertEqual(protected.read_bytes(), b"keep")
