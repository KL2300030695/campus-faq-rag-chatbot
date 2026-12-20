"""Offline tests for FAQ text preservation and citation IDs."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from rag import Record, load_records


class FAQImportTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.row = dict(id="FAQ-01", topic="Rooms", question="Which room?", answer="0012")

    def load_json(self, rows):
        path = self.root / "faq.json"
        path.write_text(json.dumps(rows), encoding="utf-8")
        return load_records(path)

    def test_numeric_text_matches_csv_verbatim(self):
        path = self.root / "faq.csv"
        path.write_text("id,topic,question,answer\nFAQ-01,Rooms,Which room?,0012\n", encoding="utf-8")
        expected = [Record(**self.row)]
        self.assertEqual(load_records(path), expected)
        self.assertEqual(self.load_json([self.row]), expected)

    def test_missing_answers_are_skipped(self):
        rows = [dict(self.row, answer=value) for value in (None, "", "   ")]
        self.assertEqual(self.load_json(rows + [self.row]), [Record(**self.row)])

    def test_duplicate_pair_keeps_first_citation_after_trimming(self):
        duplicate = dict(self.row, id="FAQ-02", answer=" 0012 ")
        self.assertEqual(self.load_json([self.row, duplicate]), [Record(**self.row)])

    def test_conflicting_answers_cannot_share_a_citation(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            self.load_json([self.row, dict(self.row, answer="0013")])
