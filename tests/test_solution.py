"""Fast checks of module boundaries on synthetic examples, with no ML runtime."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from build_notebook import NOTEBOOK, assignment, sources
from src.evaluation import verify
from src.inference import finalize
from src.preprocessing import expanded_spans, pack, price_spans
from src.reasoning import guard, refine
from src.training import run


class PriceSelectionTests(unittest.TestCase):
    def test_expanded_rules_only_for_discovering_new_spellings(self):
        text = "Могу за 300ку"
        self.assertIs(finalize.spans, price_spans.spans)
        self.assertIs(pack.spans, expanded_spans.spans)
        self.assertNotIn("300ку", [text[a:b] for a, b in finalize.spans(text)])
        self.assertIn("300ку", [text[a:b] for a, b in pack.spans(text)])

    def test_keep_buyer_offsets_and_exclude_seller(self):
        messages = [
            {"side": True, "text": "Хочу 15000"},
            {"side": False, "text": "<PHONE-#123> За 12,5к заберу?"},
        ]
        text, choices = pack.encode({"vertical": "Goods", "payload": json.dumps(messages)})
        self.assertTrue(all(text[a:b] == price for a, b, price, _ in choices))
        prices = {price for _, _, price, _ in choices}
        self.assertIn("12,5к", prices)
        self.assertTrue(prices.isdisjoint({"15000", "123"}))

    def test_conflicting_second_review_preserves_previous_offer(self):
        options = ["NONE", "12000", "13000"]
        vote = refine.decide("Goods", "13000", options, (1, 3), (2, 3))
        self.assertEqual(vote["typed"], "13000")

    def test_speaker_and_chronology(self):
        self.assertEqual(guard.price("Realty", "35000", "NONE", "S: За 35000"), "NONE")
        self.assertEqual(guard.price("Realty", "35000", "NONE", "B: За 35000"), "35000")
        self.assertEqual(guard.revision("13000", "12000", "B: За 12000\nB: 13000 заберу"), "13000")

    @patch.object(verify, "EXPECTED", 1)
    def test_csv_accepts_leading_zero_and_comma_but_rejects_seller_price(self):
        with TemporaryDirectory() as tmp:
            test = Path(tmp) / "test.csv"
            answer = Path(tmp) / "answer.csv"
            with test.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["chat_id", "vertical", "payload"])
                writer.writerow(
                    [
                        "007",
                        "Transport",
                        json.dumps(
                            [{"side": True, "text": "15000"}, {"side": False, "text": "за 12,5к"}]
                        ),
                    ]
                )
            answer.write_text('chat_id,target_price\n007,"12,5к"\n', encoding="utf-8")
            self.assertEqual(verify.verify(answer, test)[0]["Transport"]["prices"], 1)
            answer.write_text("chat_id,target_price\n007,15000\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "buyer"):
                verify.verify(answer, test)


class NotebookTests(unittest.TestCase):
    def test_all_stages_embedded_without_private_replay(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        files = assignment(notebook, "sources", "files")
        self.assertEqual(files, sources())
        self.assertFalse(
            any(name.startswith(("src/inference/", "src/reasoning/")) for name in files)
        )
        for module, *_ in run.STAGES:
            self.assertIn(module.replace(".", "/") + ".py", files)
        self.assertEqual(
            [args[-1] for _, *args in run.STAGES if "--fold" in args], ["0", "1", "2", "3"]
        )

    def test_checkpoint_reload_must_match_text_and_scores(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            header = "source,row,pred,score,best,p_none\n"
            row = "val,0,500,0.8,500,0.2\n"
            (root / "pred.csv").write_text(header + row)
            restored = root / "replay.csv"
            restored.write_text(header + row)
            run.verify_reload(root)
            for changed in ("", row + row, row.replace("500", "600"), row.replace("0.8", "nan")):
                restored.write_text(header + changed)
                with self.assertRaises(ValueError):
                    run.verify_reload(root)

    @patch("src.training.run.subprocess.run")
    def test_no_training_dispatched_on_mac(self, dispatch):
        with patch("src.paths.sys.platform", "darwin"), self.assertRaises(SystemExit):
            run.main()
        dispatch.assert_not_called()
