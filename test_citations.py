"""Offline citation checks. Run with python -m unittest test_citations."""

import json
import unittest
from unittest.mock import Mock

from rag import MIN_RELEVANCE_LOGIT, MIN_SIMILARITY, REFUSAL, Match, Record, answer_question


class CitationTests(unittest.TestCase):
    def setUp(self):
        self.hours = Match(
            Record("FAQ-01", "Library", "Opening hours?", "Monday: 9 am to 5 pm."),
            MIN_SIMILARITY, MIN_RELEVANCE_LOGIT,
        )

    def test_thresholds_are_inclusive_and_answer_is_verbatim(self):
        reply = answer_question("Hours?", lambda _: (self.hours,), lambda _: '"FAQ-01".')
        self.assertIs(reply.source, self.hours)
        self.assertEqual(reply.text, self.hours.record.answer)

    def test_filtered_rows_are_hidden_and_cannot_be_cited(self):
        other = Record("FAQ-02", "Library", "Closing time?", "Closes at noon.")
        for score, relevance in [
            (MIN_SIMILARITY - 0.01, MIN_RELEVANCE_LOGIT),
            (MIN_SIMILARITY, MIN_RELEVANCE_LOGIT - 0.01),
        ]:
            with self.subTest(score=score, relevance=relevance):
                matches = (self.hours, Match(other, score, relevance))
                generate = Mock(return_value=other.id)
                reply = answer_question("Hours?", lambda _: matches, generate)
                context = json.loads(generate.call_args.args[0])
                self.assertEqual([row["id"] for row in context["records"]], ["FAQ-01"])
                self.assertIsNone(reply.source)
                self.assertEqual(reply.text, REFUSAL)

    def test_uncovered_day_skips_generation(self):
        generate = Mock()
        reply = answer_question("Hours on Sunday?", lambda _: (self.hours,), generate)
        generate.assert_not_called()
        self.assertIsNone(reply.source)
        self.assertEqual(reply.text, REFUSAL)

    def test_unknown_or_ambiguous_selection_is_rejected(self):
        for output in ("FAQ-99", "FAQ-01 FAQ-02", "FAQ-01 opens at noon"):
            with self.subTest(output=output):
                reply = answer_question("Hours?", lambda _: (self.hours,), lambda _: output)
                self.assertIsNone(reply.source)
                self.assertEqual(reply.text, REFUSAL)
