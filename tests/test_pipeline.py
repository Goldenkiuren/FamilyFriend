"""The pipeline's transcription step, with a fake Whisper."""

from types import SimpleNamespace

import numpy as np
import pytest

from familyfriend.pipeline import AudioClip, CensorPipeline


class FakeWhisper:
    def __init__(self, guess):
        self.guess = guess

    def detect_language(self, audio, vad_filter=False):
        if isinstance(self.guess, Exception):
            raise self.guess
        return self.guess[0], self.guess[1], []

    def transcribe(self, audio, **options):
        assert options["language"] == "en"  # always pinned, whatever the guess
        word = SimpleNamespace(word=" Hello,", start=0.0, end=0.4)
        return [SimpleNamespace(words=[word])], None


@pytest.mark.parametrize(
    ("guess", "language", "warned"),
    [
        (("en", 0.99), None, False),
        (("pt", 0.93), "pt", True),
        (("pt", 0.30), None, False),  # too unsure to bother the user
        (RuntimeError("no speech"), None, False),
    ],
)
def test_language_guess(guess, language, warned):
    lines = []
    pipeline = CensorPipeline(log=lines.append)
    pipeline.whisper = FakeWhisper(guess)
    clip = AudioClip(np.zeros(8000, dtype=np.float32), 8000)
    words, found = pipeline._transcribe(clip, use_vad=True)
    assert words == [{"word": "Hello,", "start": 0.0, "end": 0.4}]
    assert found == language
    assert any(line.startswith("Warning: this sounds like 'pt'") for line in lines) == warned
