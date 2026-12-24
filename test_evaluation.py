"""Exercise evaluation and report generation without downloading models."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import evaluate
from rag import Match, Record


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(evaluate, "EVALUATION_DIR", self.root))
        self.records = [
            Record("FAQ-01", "Campus", "Where is reception?", "Block A"),
            Record("FAQ-02", "Campus", "Where is the lab?", "Block A"),
        ]
        self.enterContext(patch.object(evaluate, "load_records", return_value=self.records))
        self.retriever = self.enterContext(patch.object(evaluate, "Retriever"))
        self.model = self.enterContext(patch.object(evaluate, "LocalLLM"))
        self.report = self.root / "test_report.md"

    def write_cases(self, rows):
        (self.root / "cases.csv").write_text(
            "category,question,expected_source\n" + rows, encoding="utf-8"
        )

    def test_invalid_cases_preserve_previous_report_and_skip_models(self):
        self.report.write_text("previous", encoding="utf-8")
        for rows, error in [
            ("", "no evaluation cases"),
            ("Lookup,Where?,FAQ-99", "line 2: unknown FAQ source"),
            ("Lookup,Where?", "line 2: inconsistent field count"),
            ("Lookup,   ,FAQ-01", "line 2: category and question"),
        ]:
            with self.subTest(rows=rows):
                self.write_cases(rows)
                with self.assertRaisesRegex(ValueError, error):
                    evaluate.main()
                self.retriever.assert_not_called()
                self.model.assert_not_called()
                self.assertEqual(self.report.read_text(encoding="utf-8"), "previous")

    def test_correct_text_with_wrong_citation_fails_despite_retrieval_hit(self):
        self.write_cases("Lookup,Where is reception?,FAQ-01\nUnsupported,Tuition?,\n")
        matches = tuple(Match(row, 0.95, 4.0) for row in self.records)
        self.retriever.return_value.search.side_effect = [matches, ()]
        self.model.return_value.return_value = "FAQ-02"
        evaluate.main()
        report = self.report.read_text(encoding="utf-8")
        self.assertIn("grounded responses or refusals: **1/2**", report)
        self.assertIn("answerable questions: **1/1**", report)
        self.assertIn("unsupported questions: **1/1**", report)
        self.assertIn("Block A | Block A | FAQ-01 | FAQ-02 | FAQ-01, FAQ-02 | No |", report)

    def test_spreadsheet_export_preserves_quoted_question_and_citation(self):
        (self.root / "cases.csv").write_text(
            ' expected_source , question , category \n'
            ' FAQ-01 ,"On campus, where is reception?", Lookup \n',
            encoding="utf-8-sig",
        )
        search = self.retriever.return_value.search
        search.return_value = (Match(self.records[0], 0.95, 4.0),)
        self.model.return_value.return_value = "FAQ-01"
        evaluate.main()
        search.assert_called_once_with("On campus, where is reception?")
        self.assertIn("grounded responses or refusals: **1/1**", self.report.read_text(encoding="utf-8"))

    def test_duplicate_source_header_cannot_turn_lookup_into_refusal(self):
        for duplicate in ("expected_source", " expected_source "):
            with self.subTest(duplicate=duplicate):
                (self.root / "cases.csv").write_text(
                    f"category,question,expected_source,{duplicate}\n"
                    "Lookup,Where is reception?,FAQ-01,\n",
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, "duplicate column"):
                    evaluate.main()
                self.retriever.assert_not_called()
                self.model.assert_not_called()
                self.assertFalse(self.report.exists())
