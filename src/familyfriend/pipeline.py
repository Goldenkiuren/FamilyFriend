"""End-to-end censoring pipeline: transcribe -> analyze -> render.

Runs in two phases to keep peak VRAM low: all text analysis (Whisper, RoBERTa,
Qwen) happens first, then the NLP models are parked in RAM before F5-TTS is
loaded for synthesis. :meth:`CensorPipeline.render` runs the second phase alone,
for censoring decisions fixed by hand.
"""

import gc
import os
import time
from dataclasses import dataclass, field

import numpy as np
import soundfile as sf
import torch
import torchaudio
from faster_whisper import WhisperModel

from familyfriend.audio_censor import AudioCensor
from familyfriend.config import (
    AUDIO_EXTENSIONS,
    DEFAULT_THRESHOLDS,
    MODE_BEEP,
    MODE_CLONE,
    MODE_REWRITE,
    MODES,
    TTS_MODES,
    WHISPER_LANGUAGE,
    WHISPER_MODEL,
    WHISPER_SAMPLE_RATE,
)
from familyfriend.toxicity import ToxicCensor
from familyfriend.transcript import group_into_phrases, transcript_report
from familyfriend.wordlist import WordList

# Below this Whisper language-ID probability, a non-English guess is not reported.
LANGUAGE_WARNING_PROBABILITY = 0.5


@dataclass
class AudioClip:
    samples: np.ndarray  # mono float32
    sample_rate: int
    subtype: str | None = None  # soundfile subtype, to preserve bit depth on save

    @property
    def duration(self):
        return len(self.samples) / self.sample_rate


@dataclass
class Options:
    modes: tuple = MODES  # any of MODE_BEEP, MODE_CLONE, MODE_REWRITE
    thresholds: dict = field(default_factory=lambda: dict(DEFAULT_THRESHOLDS))
    use_vad: bool = True
    words: WordList = field(default_factory=WordList)  # your own words


@dataclass
class ModeResult:
    mode: str
    intervals: list  # what was censored (see familyfriend.transcript)
    audio: np.ndarray
    regions: list  # (start, end) of each edit, in seconds of the output audio


@dataclass
class CensorResult:
    words: list  # Whisper words of the original
    outputs: dict  # mode -> ModeResult
    seconds: float  # processing time
    language: str | None = None  # Whisper's guess, when it isn't English


def load_audio_file(path):
    """Read an audio file at its native sample rate, mixed down to mono."""
    waveform, sample_rate = torchaudio.load(path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    samples = np.ascontiguousarray(waveform.squeeze(0).numpy(), dtype=np.float32)

    subtype = None
    try:
        info = sf.info(path)
        if info.subtype and info.subtype.upper().startswith(("PCM_", "FLOAT", "DOUBLE")):
            subtype = info.subtype
    except Exception:
        pass
    return AudioClip(samples, sample_rate, subtype)


class CensorPipeline:
    """Holds the models between runs; they are loaded on first use."""

    def __init__(self, log=print):
        self.log = log
        self.whisper = None
        self.toxic_censor = None
        self.voice_cloner = None
        self._whisper_loaded_before = False

    def process(self, clip, options, transcript=None):
        """Censor ``clip`` with each of ``options.modes``.

        ``transcript`` is an earlier result's ``(words, language)`` for the same
        clip, to skip Whisper."""
        modes = [m for m in MODES if m in options.modes]
        if not modes:
            raise ValueError("choose at least one censor mode")
        started = time.time()

        self._require_cuda()
        if self.toxic_censor is None:  # cheap: its models load on first use
            self.toxic_censor = ToxicCensor(log=self.log)
        self.toxic_censor.thresholds = dict(options.thresholds)
        self.toxic_censor.dictionary = options.words.dictionary()

        # Phase 1: transcription + analysis
        if transcript is None:
            words, language = self._transcribe(clip, options.use_vad)
        else:
            words, language = transcript
            self.log("Reusing the transcript from the last run of this clip.")
        if MODE_REWRITE in modes:
            # Whisper is done; free its VRAM for the LLM (and F5-TTS from a
            # previous run). Both are reloaded on demand.
            self._release_gpu_models("whisper", "voice_cloner")
        intervals = {mode: self._analyze(mode, words) for mode in modes}

        # Phase 2: synthesis
        outputs = self._synthesize(clip, words, intervals)
        return CensorResult(words, outputs, self._done(started, clip), language)

    def render(self, clip, words, intervals):
        """Phase 2 alone: render ``intervals`` (mode -> intervals, e.g. fixed by
        hand) without transcribing or analysing again."""
        started = time.time()
        self._require_cuda()
        self.log("Re-rendering with your fixes...")
        outputs = self._synthesize(clip, words, intervals)
        return CensorResult(words, outputs, self._done(started, clip))

    def _synthesize(self, clip, words, intervals):
        modes = [m for m in MODES if m in intervals]
        if any(m in TTS_MODES for m in modes):
            if self.toxic_censor is not None:
                self.toxic_censor.offload_models()
            self._load_voice_cloner()

        censor = AudioCensor(sample_rate=clip.sample_rate, log=self.log)
        outputs = {}
        for mode in modes:
            found = len(intervals[mode])
            self.log(f"[{mode.upper()}] {found} occurrence(s) found. Editing audio...")
            audio, regions = self._render(censor, mode, clip.samples, words, intervals[mode])
            outputs[mode] = ModeResult(mode, intervals[mode], audio, regions)
        return outputs

    def _done(self, started, clip):
        seconds = time.time() - started
        self.log(f"Done in {seconds:.1f}s ({clip.sample_rate} Hz, mono).")
        return seconds

    # ------------------------------------------------------------------
    def _transcribe(self, clip, use_vad):
        """Returns ``(words, language)``; language is set only when the speech
        doesn't sound like English (Whisper is still pinned to English)."""
        self._load_whisper()
        audio = _resample(clip.samples, clip.sample_rate, WHISPER_SAMPLE_RATE)
        language = None
        try:
            guess, probability, _ = self.whisper.detect_language(audio, vad_filter=use_vad)
            if guess != WHISPER_LANGUAGE and probability >= LANGUAGE_WARNING_PROBABILITY:
                language = guess
                self.log(
                    f"Warning: this sounds like '{guess}' speech, not English. "
                    "FamilyFriend only understands English, so expect misses."
                )
        except Exception:  # no speech for the VAD to keep, etc.: not worth failing over
            pass
        self.log(f"Transcribing with Whisper (VAD filter {'on' if use_vad else 'off'})...")
        segments, _ = self.whisper.transcribe(
            audio,
            language=WHISPER_LANGUAGE,
            word_timestamps=True,
            beam_size=5,
            vad_filter=use_vad,
        )
        words = [
            {"word": w.word.strip(), "start": w.start, "end": w.end}
            for segment in segments
            for w in (segment.words or [])
        ]
        return words, language

    def _analyze(self, mode, words):
        if mode == MODE_REWRITE:
            phrases = group_into_phrases(words)
            self.log(f"[REWRITE] Scoring {len(phrases)} phrase(s) for toxicity...")
            return self.toxic_censor.detect_and_rewrite(phrases)
        return self.toxic_censor.find_profanity(words, with_synonyms=mode == MODE_CLONE)

    def _render(self, censor, mode, samples, words, intervals):
        if mode == MODE_BEEP:
            return censor.apply_beeps(samples, intervals)
        if mode == MODE_CLONE:
            return censor.replace_with_synonyms(samples, words, intervals, self.voice_cloner)
        return censor.replace_with_rewrites(samples, words, intervals, self.voice_cloner)

    # ------------------------------------------------------------------
    @staticmethod
    def _require_cuda():
        if not torch.cuda.is_available():
            raise RuntimeError(
                "No NVIDIA (CUDA) GPU detected. FamilyFriend needs a CUDA GPU to run "
                "Whisper, RoBERTa, Qwen and F5-TTS; CPU execution is not supported."
            )

    def _load_whisper(self):
        if self.whisper is not None:
            return
        if self._whisper_loaded_before:
            self.log("Reloading Whisper...")
        else:
            self.log("Loading Whisper... (the first run downloads several GB)")
        try:
            self.whisper = WhisperModel(WHISPER_MODEL, device="cuda", compute_type="float16")
        except Exception as e:
            raise RuntimeError(f"Failed to load Whisper: {e}. {_load_hint(e)}") from e
        self._whisper_loaded_before = True

    def _load_voice_cloner(self):
        if self.voice_cloner is not None:
            return
        self.log("Loading F5-TTS voice cloning model...")
        from familyfriend.voice_cloner import VoiceCloner  # heavy import, only when needed

        try:
            self.voice_cloner = VoiceCloner()
        except Exception as e:
            raise RuntimeError(f"Failed to load F5-TTS: {e}. {_load_hint(e)}") from e

    def _release_gpu_models(self, *names):
        for name in names:
            setattr(self, name, None)
        gc.collect()
        torch.cuda.empty_cache()


def save_results(result, clip, folder, base_name, ext=".wav", transcripts=True):
    """Write each mode's audio (and transcript) as ``<base_name>_<mode><ext>``.

    Returns the paths written."""
    if ext.lower() not in AUDIO_EXTENSIONS:
        raise ValueError(f"unsupported output format {ext!r}")
    os.makedirs(folder, exist_ok=True)
    written = []
    for mode, output in result.outputs.items():
        path = os.path.join(folder, f"{base_name}_{mode}{ext}")
        write_audio(path, output.audio, clip.sample_rate, clip.subtype)
        written.append(path)
        if transcripts:
            path = os.path.join(folder, f"{base_name}_{mode}_transcript.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write(transcript_report(result.words, output.intervals, mode))
            written.append(path)
    return written


def write_audio(path, samples, sample_rate, subtype=None):
    """Write with soundfile (preserving bit depth for WAV), falling back to
    torchaudio for formats the local libsndfile cannot encode."""
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == ".wav":
            sf.write(path, samples, sample_rate, subtype=subtype)
        else:
            sf.write(path, samples, sample_rate)
    except Exception:
        torchaudio.save(
            path, torch.from_numpy(samples).unsqueeze(0), sample_rate, format=ext.lstrip(".")
        )


def _load_hint(error):
    if "out of memory" in str(error).lower():
        return "Not enough free GPU memory: close other programs using the GPU and try again."
    return "The first run downloads the weights: check your internet connection and disk space."


def _resample(samples, rate, target_rate):
    if rate == target_rate:
        return np.ascontiguousarray(samples, dtype=np.float32)
    tensor = torch.as_tensor(samples, dtype=torch.float32).unsqueeze(0)
    out = torchaudio.functional.resample(tensor, rate, target_rate)
    return np.ascontiguousarray(out.squeeze(0).numpy(), dtype=np.float32)
