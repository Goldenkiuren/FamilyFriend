import numpy as np
import pytest

from familyfriend.audio_censor import AudioCensor

RATE = 16_000


def speech(seconds):
    """Bursts of noise for 'words' with silent gaps, so pause detection has something to find."""
    rng = np.random.default_rng(0)
    audio = np.zeros(int(seconds * RATE), dtype=np.float32)
    for start in np.arange(0.2, seconds - 0.5, 0.6):
        a, b = int(start * RATE), int((start + 0.4) * RATE)
        audio[a:b] = 0.3 * rng.standard_normal(b - a).astype(np.float32)
    return audio


def word_list(n):
    return [{"word": f"w{i}", "start": 0.2 + 0.6 * i, "end": 0.6 + 0.6 * i} for i in range(n)]


class FakeCloner:
    def __init__(self, seconds=0.5, fail=False):
        self.seconds, self.fail, self.calls = seconds, fail, []

    def generate(self, reference_audio, ref_text, text, output_rate, speed=1.0):
        self.calls.append(text)
        if self.fail:
            raise RuntimeError("no GPU today")
        t = np.arange(int(self.seconds * output_rate)) / output_rate
        return (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_beeps_keep_the_length_and_report_regions():
    audio = speech(3.0)
    words = word_list(4)
    out, regions = AudioCensor(RATE).apply_beeps(audio, [dict(words[1], replacement=None)])
    assert len(out) == len(audio)
    assert len(regions) == 1
    start, end = regions[0]
    assert 0.7 <= start < end <= 1.3
    assert not np.array_equal(out, audio)


def test_synonym_clone_splices_and_logs():
    audio = speech(4.0)
    words = word_list(5)
    words[-1]["word"] += "."
    lines = []
    cloner = FakeCloner(seconds=1.0)
    words[2]["word"] = "damn,"
    hit = dict(words[2], replacement="darn")
    out, regions = AudioCensor(RATE, log=lines.append).replace_with_synonyms(
        audio, words, [hit], cloner
    )
    # The whole phrase is regenerated, keeping the swapped word's punctuation.
    assert cloner.calls == ["w0 w1 darn, w3 w4."]
    assert len(regions) == 1
    assert lines == ["[CLONE] Regenerating 1 phrase(s) in the speaker's voice..."]
    assert regions[0][1] == pytest.approx(regions[0][0] + 1.0, abs=0.1)
    assert np.max(np.abs(out)) <= 0.99


def test_failed_synthesis_beeps_and_says_so():
    audio = speech(3.0)
    words = word_list(4)
    lines = []
    hit = dict(words[1], replacement="darn")
    out, regions = AudioCensor(RATE, log=lines.append).replace_with_synonyms(
        audio, words, [hit], FakeCloner(fail=True)
    )
    assert len(regions) == 1
    assert lines[-1].startswith("[CLONE] Voice synthesis failed, so that part was beeped")
