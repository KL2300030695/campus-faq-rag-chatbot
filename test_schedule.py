"""Offline regression tests for schedule parsing and source eligibility."""

import unittest
from unittest.mock import Mock

from rag import REFUSAL, Match, Record, answer_question, mentioned_days


class ScheduleTests(unittest.TestCase):
    def test_weekday_range_spellings(self):
        expected = {"monday", "tuesday", "wednesday", "thursday", "friday"}
        for phrase in (
            "Mondays through Fridays", "Monday thru Friday", "Monday—Friday",
            "Monday to Friday", "MONDAY-FRIDAY", "weekdays",
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(mentioned_days(phrase), expected)

    def test_range_wraps_across_sunday(self):
        self.assertEqual(
            mentioned_days("Fridays–Mondays"),
            {"friday", "saturday", "sunday", "monday"},
        )

    def test_separate_days_do_not_imply_a_range(self):
        self.assertEqual(mentioned_days("Monday and Friday"), {"monday", "friday"})

    def test_endpoints_alone_cannot_support_a_whole_range(self):
        record = Record("FAQ-01", "Library", "Hours?", "Monday and Friday only.")
        generate = Mock(return_value=record.id)
        reply = answer_question(
            "Library hours Mondays through Fridays?",
            lambda _: (Match(record, 0.95, 4.0),),
            generate,
        )
        generate.assert_not_called()
        self.assertEqual(reply.text, REFUSAL)
        self.assertIsNone(reply.source)

    def test_day_inside_a_range_can_use_the_source(self):
        record = Record("FAQ-02", "Library", "Hours?", "Monday thru Friday, 9 to 5.")
        match = Match(record, 0.95, 4.0)
        reply = answer_question("Wednesday hours?", lambda _: (match,), lambda _: record.id)
        self.assertIs(reply.source, match)
        self.assertEqual(reply.text, record.answer)
