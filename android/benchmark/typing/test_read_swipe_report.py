#!/usr/bin/env python3
"""Unit tests for read_swipe_report.py using synthetic fixtures only."""

import pathlib
import unittest

import read_swipe_report as rsr

SAMPLE_COPIED_REPORT = """\
Hex swipe report, Hex 0.2.4-fold.23, since 2027-01-02
folded, one-handed: 120 swipes, 18 misread (15.0%): 12 picked another word (sure), 6 deleted and replaced (likely). 3 only deleted (unsure, not counted).
unfolded, full width: 30 swipes, 1 misread (3.3%): 1 picked another word (sure), 0 deleted and replaced (likely). 0 only deleted (unsure, not counted).
Larger swipe language model: 50 swipes tried, 47 in time, 3 over 50 ms (old way answered).
Misread words, newest first. Distances are in keys, from where the swipe started and ended to the right word's first and last key:
world → would · picked another word (sure) · choice 1 in the strip · start 0.2, end 0.3 · 200 dp, folded, one-handed · 2027-01-02
form → from · picked another word (sure) · choice 2 in the strip · start 0.1, end 0.2 · 200 dp, folded, one-handed · 2027-01-02
with → wish · picked another word (sure) · choice 1 in the strip · start 0.2, end 0.4 · 200 dp, folded, one-handed · 2027-01-02
that → than · picked another word (sure) · choice 1 in the strip · start 0.1, end 0.2 · 200 dp, folded, one-handed · 2027-01-02
have → gave · picked another word (sure) · choice 1 in the strip · start 0.2, end 0.1 · 200 dp, folded, one-handed · 2027-01-02
good → food · picked another word (sure) · choice 1 in the strip · start 0.3, end 0.2 · 200 dp, folded, one-handed · 2027-01-02
time → tone · picked another word (sure) · choice 2 in the strip · start 0.2, end 0.2 · 200 dp, folded, one-handed · 2027-01-02
want → wait · picked another word (sure) · choice 1 in the strip · start 0.2, end 0.1 · 200 dp, folded, one-handed · 2027-01-02
home → hope · picked another word (sure) · choice 1 in the strip · start 0.1, end 0.2 · 200 dp, folded, one-handed · 2027-01-02
back → pack · deleted it and wrote another (likely) · not in the strip · start 0.9, end 0.2 · 200 dp, folded, one-handed · 2027-01-02
some → zxqvblorp · deleted it and wrote another (likely) · not in the strip · start 0.2, end 0.3 · 200 dp, folded, one-handed · 2027-01-02
test → (nothing) · only deleted it (unsure) · start 0.4, end 0.5 · 200 dp, folded, one-handed · 2027-01-02
"""

SAMPLE_TSV = (
    "Picked\tworld\twould\t1\t2027-01-02\tfolded, one-handed\t200\t30.0\t40.0\t"
    "119,45,20;100,120,60\t45,20,0;120,60,250\n"
    "Right\tagain\tagain\t0\t2027-01-02\tfolded, one-handed\t200\t30.0\t40.0\t"
    "97,30,60;110,180,100\t30,60,0;180,100,200\n"
)


class ReadSwipeReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lexicon = rsr.HxtmLexicon.load(rsr.DEFAULT_HEXTM)

    def test_loads_real_en_hextm(self):
        self.assertTrue(self.lexicon.in_vocab("would"))
        self.assertTrue(self.lexicon.in_vocab("don't"))
        self.assertFalse(self.lexicon.in_vocab("zxqvblorp"))
        self.assertIsNotNone(self.lexicon.unigram_cost("the"))

    def test_parses_copied_report_and_classifies_causes(self):
        parsed = rsr.parse_report_text(SAMPLE_COPIED_REPORT)
        self.assertEqual(parsed.version, "0.2.4-fold.23")
        self.assertEqual(parsed.since, "2027-01-02")
        self.assertEqual(len(parsed.modes), 2)
        self.assertEqual(len(parsed.entries), 12)
        self.assertEqual(parsed.swipe_lm, rsr.SwipeLmTiming(50, 47, 3))

        summary = rsr.analyze(parsed, self.lexicon)
        self.assertEqual(summary["confirmed_entries"], 11)
        self.assertEqual(summary["buckets"]["in_strip"], 9)
        self.assertEqual(summary["buckets"]["endpoint_offset"], 1)
        self.assertEqual(summary["buckets"]["oov"], 1)
        self.assertEqual(summary["verdict"], "larger_lm_first")

    def test_redacted_output_contains_no_user_words(self):
        parsed = rsr.parse_report_text(SAMPLE_COPIED_REPORT)
        summary = rsr.analyze(parsed, self.lexicon)
        redacted = rsr.format_report(summary, redact=True)
        for secret_word in ("zxqvblorp", "would", "world", "pack", "wish"):
            self.assertNotIn(secret_word, redacted)
        self.assertIn("REDACTED", redacted)
        self.assertIn("larger_lm_first", redacted)

    def test_parses_raw_swipes_tsv(self):
        # Without counts.tsv: Right row weighted by SHARE=5 -> total = 5 + 1 = 6, marked estimated.
        parsed = rsr.parse_report_text(SAMPLE_TSV)
        self.assertEqual(parsed.source_kind, "swipes_tsv_estimated")
        self.assertEqual(len(parsed.modes), 1)
        self.assertEqual(parsed.modes[0].total, 6)
        self.assertEqual(parsed.modes[0].misread, 1)
        self.assertEqual(len(parsed.entries), 1)
        self.assertAlmostEqual(parsed.entries[0].start_off, 0.0, places=5)
        self.assertAlmostEqual(parsed.entries[0].end_off, 0.0, places=5)
        formatted = rsr.format_report(rsr.analyze(parsed, self.lexicon), redact=True)
        self.assertIn("WARNING: counts.tsv not supplied", formatted)

        # With counts.tsv + lm.tsv: exact totals and LM timing.
        exact = rsr.parse_swipes_tsv(
            SAMPLE_TSV.splitlines(),
            counts_lines=["since\t2027-01-02", "folded, one-handed\t99\t1\t0\t0"],
            lm_text="40\t38\t2\n",
        )
        self.assertEqual(exact.source_kind, "swipes_tsv+counts_tsv")
        self.assertEqual(exact.modes[0].total, 100)
        self.assertEqual(exact.modes[0].misread, 1)
        self.assertEqual(exact.swipe_lm, rsr.SwipeLmTiming(40, 38, 2))


if __name__ == "__main__":
    unittest.main()
