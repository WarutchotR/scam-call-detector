import unittest

from app.text_utils import merge_segments, verdict_from_prediction


class VerdictTests(unittest.TestCase):
    def test_label_1_is_scam_and_label_0_is_safe(self):
        self.assertEqual(verdict_from_prediction("LABEL_1", 0.95), "SCAM")
        self.assertEqual(verdict_from_prediction("LABEL_0", 0.95), "SAFE")

    def test_named_labels(self):
        self.assertEqual(verdict_from_prediction("SCAM", 0.8), "SCAM")
        self.assertEqual(verdict_from_prediction("SAFE", 0.8), "SAFE")

    def test_low_confidence_is_safe_even_for_scam(self):
        self.assertEqual(verdict_from_prediction("LABEL_1", 0.59), "SAFE")

    def test_middle_confidence_waits(self):
        self.assertEqual(verdict_from_prediction("LABEL_1", 0.6), "WAIT")
        self.assertEqual(verdict_from_prediction("LABEL_1", 0.74), "WAIT")
        self.assertEqual(verdict_from_prediction("LABEL_0", 0.7), "WAIT")

    def test_threshold_is_inclusive_at_0_75(self):
        self.assertEqual(verdict_from_prediction("LABEL_1", 0.75), "SCAM")

    def test_unknown_label_is_never_scam(self):
        self.assertEqual(verdict_from_prediction("OTHER", 0.99), "SAFE")


def seg(start, end, speaker):
    return {"start": start, "end": end, "speaker": speaker}


class MergeSegmentsTests(unittest.TestCase):
    def test_empty_and_none(self):
        self.assertEqual(merge_segments([]), [])
        self.assertEqual(merge_segments(None), [])

    def test_joins_same_speaker_with_small_gap(self):
        out = merge_segments([seg(0, 3, "A"), seg(3.2, 6, "A")])
        self.assertEqual(out, [seg(0, 6, "A")])

    def test_joins_short_turn_even_with_larger_gap(self):
        out = merge_segments([seg(0, 1, "A"), seg(2, 4, "A")])
        self.assertEqual(out, [seg(0, 4, "A")])

    def test_does_not_join_long_turn_after_big_gap(self):
        out = merge_segments([seg(0, 4, "A"), seg(6, 9, "A")])
        self.assertEqual(len(out), 2)

    def test_never_joins_different_speakers(self):
        # A short receiver turn must not swallow the caller's next sentence.
        out = merge_segments([seg(0, 4, "CALLER"), seg(4.1, 4.8, "RECV"), seg(4.9, 9, "CALLER")])
        self.assertEqual([s["speaker"] for s in out], ["CALLER", "RECV", "CALLER"])

    def test_respects_max_duration(self):
        out = merge_segments([seg(0, 6, "A"), seg(6.1, 12, "A")], max_duration=10.0)
        self.assertEqual(len(out), 2)

    def test_does_not_mutate_input(self):
        raw = [seg(0, 3, "A"), seg(3.1, 6, "A")]
        merge_segments(raw)
        self.assertEqual(raw, [seg(0, 3, "A"), seg(3.1, 6, "A")])


if __name__ == "__main__":
    unittest.main()
