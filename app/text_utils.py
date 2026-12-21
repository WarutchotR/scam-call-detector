"""Pure helpers used by the pipeline.

They have no model or audio dependencies, so they can be unit-tested without
torch, transformers or a GPU.
"""
# The fine-tuned scam detector was trained with 0 = SAFE, 1 = SCAM. Its saved
# config has no id2label, so the pipeline reports LABEL_0 / LABEL_1.
SCAM_LABELS = {"SCAM", "LABEL_1"}

LOW_CONFIDENCE = 0.6
WAIT_CONFIDENCE = 0.75

def verdict_from_prediction(label, score):
    """Turn a classifier label and confidence into SAFE, WAIT or SCAM."""
    predicted = "SCAM" if label in SCAM_LABELS else "SAFE"
    if score < LOW_CONFIDENCE:
        return "SAFE"
    if score < WAIT_CONFIDENCE:
        return "WAIT"
    return predicted


def merge_segments(raw_segments, min_duration=2.5, max_gap=0.5, max_duration=10.0):
    """Join consecutive diarization turns of the same speaker so Whisper gets whole sentences.

    Turns of different speakers are never joined: the merged segment keeps one
    speaker, and only CALLER segments are classified, so joining a short receiver
    turn with the caller's next sentence would hide that sentence from BERT.
    """
    merged = []
    for seg in raw_segments or []:
        prev = merged[-1] if merged else None
        if (
            prev is not None
            and seg["speaker"] == prev["speaker"]
            and (seg["start"] - prev["end"] <= max_gap or prev["end"] - prev["start"] < min_duration)
            and seg["end"] - prev["start"] <= max_duration
        ):
            prev["end"] = max(prev["end"], seg["end"])
        else:
            merged.append(dict(seg))
    return merged
