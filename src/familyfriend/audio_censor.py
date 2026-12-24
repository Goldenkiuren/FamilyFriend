"""Audio editing (DSP): beeps, boundary detection, and splicing re-synthesized
speech back into the original recording.

All work happens at the recording's native sample rate; Whisper timestamps are
in seconds, so they convert directly. Every public method returns
``(audio, regions)``: the edited audio and the ``(start, end)`` times, in seconds
of the *output*, of each edit.
"""

import numpy as np

from familyfriend.config import CLONE_FALLBACK
from familyfriend.transcript import group_into_phrases, interval_key, respell


class AudioCensor:
    def __init__(self, sample_rate, beep_freq=1000.0, crossfade_samples=512, log=print):
        self.sample_rate = sample_rate
        self.log = log
        self.beep_freq = beep_freq
        self.crossfade_samples = crossfade_samples

    # ==========================================================
    # Mode 1: beep
    # ==========================================================
    def apply_beeps(self, audio, intervals):
        """Overwrite each interval with a beep, tightened to the word's real
        acoustic boundaries."""
        out = audio.copy()
        sr = self.sample_rate
        duration = len(audio) / sr
        margin = int(0.01 * sr)
        regions = []

        for t in intervals:
            raw_start = int(max(0.0, t["start"]) * sr)
            raw_end = int(min(duration, t["end"]) * sr)
            tight_start, tight_end = self._tight_word_bounds(audio, raw_start, raw_end)

            start = max(0, tight_start - margin)
            end = min(len(out), tight_end + margin)
            if end <= start:
                continue
            beep = self._generate_beep((end - start) / sr)
            n = min(len(beep), end - start)
            out[start : start + n] = beep[:n]
            regions.append((start / sr, (start + n) / sr))
        return out, regions

    # ==========================================================
    # Mode 2: synonym clone
    # ==========================================================
    def replace_with_synonyms(self, audio, words, intervals, voice_cloner):
        """Re-synthesize every phrase that contains a profane word, with synonyms
        swapped in. The phrase's own audio is the voice reference, which keeps
        F5-TTS's speaking rate close to the original."""
        jobs = self._synonym_jobs(words, intervals)
        if jobs:
            self.log(f"[CLONE] Regenerating {len(jobs)} phrase(s) in the speaker's voice...")
        return self._render_jobs(audio, words, jobs, voice_cloner, "CLONE")

    def _synonym_jobs(self, words, intervals):
        if not words or not intervals:
            return []
        toxic = {interval_key(t["start"]): t for t in intervals}
        jobs = []
        offset = 0
        for phrase in group_into_phrases(words):
            first, last = offset, offset + len(phrase) - 1
            offset += len(phrase)

            ref_words, gen_words, has_toxic = [], [], False
            for w in phrase:
                clean = w["word"].strip()
                hit = toxic.get(interval_key(w["start"]))
                ref_words.append(clean)
                if hit is not None:
                    has_toxic = True
                    # Keeps the word's punctuation, which shapes F5's phrasing.
                    gen_words.append(respell(clean, hit["replacement"] or CLONE_FALLBACK))
                else:
                    gen_words.append(clean)
            if not has_toxic:
                continue

            end = phrase[-1]["end"]
            jobs.append(
                {
                    "start": phrase[0]["start"],
                    "end": end,
                    "prev_end": words[first - 1]["end"] if first > 0 else 0.0,
                    "next_start": words[last + 1]["start"] if last < len(words) - 1 else end + 1.0,
                    "ref_text": " ".join(ref_words).strip(),
                    "gen_text": " ".join(gen_words).strip(),
                    "is_rewrite": False,
                }
            )
        return jobs

    # ==========================================================
    # Mode 3: contextual rewrite
    # ==========================================================
    def replace_with_rewrites(self, audio, words, intervals, voice_cloner):
        """Re-synthesize each toxic region with the LLM's rewrite."""
        jobs = [
            {
                "start": t["start"],
                "end": t["end"],
                "prev_end": max(0, t["start"] - 0.5),
                "next_start": t["end"] + 0.5,
                "ref_text": t["word"],
                # Normalizes stray ALL CAPS from the LLM before synthesis.
                "gen_text": t["replacement"].capitalize(),
                "is_rewrite": True,
            }
            for t in intervals
        ]
        if jobs:
            self.log(f"[REWRITE] Speaking {len(jobs)} rewrite(s) in the speaker's voice...")
        return self._render_jobs(audio, words, jobs, voice_cloner, "REWRITE")

    def _region_reference(self, audio, words, region_start, region_end, target_sec=6.0):
        """Short (~target_sec) voice reference taken from the region itself.

        Long references make F5-TTS echo or repeat them, so the clip is capped.
        It ends on a word boundary so ``ref_text`` matches the audio exactly.
        Returns ``(ref_audio, ref_text)``."""
        sr = self.sample_rate
        run = []
        for w in words:
            if w["end"] <= region_start - 1e-3 or w["start"] >= region_end + 1e-3:
                continue
            run.append(w)
            if run[-1]["end"] - run[0]["start"] >= target_sec:
                break

        if not run:
            s = max(0, int(region_start * sr))
            e = min(len(audio), int(min(region_end, region_start + target_sec) * sr))
            return audio[s:e], ""

        s = max(0, int(run[0]["start"] * sr))
        e = min(len(audio), int(run[-1]["end"] * sr))
        return audio[s:e], " ".join(w["word"] for w in run).strip()

    # ==========================================================
    # Shared synthesis + splicing
    # ==========================================================
    def _render_jobs(self, audio, words, jobs, voice_cloner, tag):
        """Synthesize each job and splice it in, cutting at pauses, matching
        loudness and using equal-power crossfades. Falls back to a beep if
        synthesis fails."""
        sr = self.sample_rate
        out = audio.copy()
        splices = []  # (start, inserted length, change in total length), back to front

        # Back to front, so earlier sample indices stay valid as lengths change.
        for job in reversed(jobs):
            start = self._find_pause(audio, job["start"], job["prev_end"], is_start=True)
            end = self._find_phrase_end(audio, job["end"], job["next_start"])
            start = max(0, min(start, len(out)))
            end = max(start, min(end, len(out)))
            if end <= start:
                continue

            gen_text = job["gen_text"]
            if job["is_rewrite"]:
                ref_audio, ref_text = self._region_reference(audio, words, job["start"], job["end"])
                speed = 1.0
            else:
                ref_audio = audio[start:end]
                ref_text = job["ref_text"]
                # A synonym shorter than the original word would make F5 speak
                # faster; slow it down proportionally (never speed up, floor 0.82).
                ratio = len(gen_text.encode()) / max(1, len(ref_text.encode()))
                speed = float(min(1.0, max(0.82, ratio)))

            print(
                f"[dsp] '{ref_text}' -> '{gen_text}' "
                f"(ref {len(ref_audio) / sr:.1f}s, speed {speed:.2f})"
            )
            try:
                generated = voice_cloner.generate(
                    reference_audio=ref_audio,
                    ref_text=ref_text,
                    text=gen_text,
                    speed=speed,
                    output_rate=sr,
                )
                generated = self._trim_edges(generated)
                if len(generated) < int(0.05 * sr):
                    raise ValueError("F5-TTS output is empty or too short")
                generated = self._match_rms(generated, self._rms(audio[start:end]))
            except Exception as e:
                self.log(f"[{tag}] Voice synthesis failed, so that part was beeped: {e}")
                generated = self._generate_beep((end - start) / sr)
            before = len(out)
            out = self._splice(out, generated, start, end)
            splices.append((start, len(generated), len(out) - before))

        peak = float(np.max(np.abs(out))) if len(out) else 0.0
        if peak > 0.99:  # safety limiter
            out = (out * (0.99 / peak)).astype(np.float32)
        return out, self._output_regions(splices)

    def _output_regions(self, splices):
        """Where each splice ended up in the output: an edit is shifted by the
        length changes of all the edits before it."""
        regions = []
        shift = 0
        for start, length, delta in reversed(splices):  # front to back
            begin = start + shift
            regions.append((begin / self.sample_rate, (begin + length) / self.sample_rate))
            shift += delta
        return regions

    # ==========================================================
    # DSP helpers
    # ==========================================================
    @staticmethod
    def _rms(audio):
        if len(audio) == 0:
            return 0.0
        return float(np.sqrt(np.mean(audio.astype(np.float64) ** 2) + 1e-12))

    def _match_rms(self, segment, target_rms, max_gain=4.0, min_gain=0.25):
        """Match the generated segment's loudness to the audio it replaces."""
        current = self._rms(segment)
        if current < 1e-6 or target_rms <= 0:
            return segment
        gain = float(min(max(target_rms / current, min_gain), max_gain))
        return (segment * gain).astype(np.float32)

    def _trim_edges(self, audio, lead_thr=0.02, tail_thr=0.006, margin_ms=35):
        """Trim silence around generated audio. The tail threshold is lower (plus
        a margin) so weak final syllables are not cut off."""
        if len(audio) == 0:
            return audio
        a = np.abs(audio)
        peak = float(np.max(a))
        if peak < 1e-4:
            return audio
        lead = np.where(a > lead_thr * peak)[0]
        tail = np.where(a > tail_thr * peak)[0]
        if len(lead) == 0 or len(tail) == 0:
            return audio
        margin = int((margin_ms / 1000.0) * self.sample_rate)
        return audio[max(0, lead[0] - margin) : min(len(audio), tail[-1] + 1 + margin)]

    def _generate_beep(self, duration):
        t = np.linspace(0, duration, int(self.sample_rate * duration), False)
        beep = 0.5 * np.sin(self.beep_freq * t * 2 * np.pi)
        fade = int(self.sample_rate * 0.01)
        if len(beep) > 2 * fade:
            beep[:fade] *= np.linspace(0, 1, fade)
            beep[-fade:] *= np.linspace(1, 0, fade)
        return beep.astype(np.float32)

    @staticmethod
    def _crossfade(a, b, fade_samples):
        """Equal-power overlap-add of two segments (no gaps, no clicks)."""
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        if len(a) == 0:
            return b.copy()
        if len(b) == 0:
            return a.copy()
        f = int(min(fade_samples, len(a), len(b)))
        if f <= 0:
            return np.concatenate([a, b])
        ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
        mid = a[-f:] * np.cos(0.5 * np.pi * ramp) + b[:f] * np.sin(0.5 * np.pi * ramp)
        return np.concatenate([a[:-f], mid, b[f:]]).astype(np.float32)

    def _splice(self, audio, insert, start, end):
        """Replace ``audio[start:end]`` with ``insert`` (at its natural length),
        crossfading both edges."""
        out = self._crossfade(audio[:start], insert, self.crossfade_samples)
        return self._crossfade(out, audio[end:], self.crossfade_samples)

    def _tight_word_bounds(self, audio, start_idx, end_idx, search_margin_ms=150, window_ms=10):
        """Beep mode: use RMS + zero-crossing rate to wrap just the word itself."""
        sr = self.sample_rate
        margin = int((search_margin_ms / 1000.0) * sr)
        search_start = max(0, start_idx - margin)
        search_end = min(len(audio), end_idx + margin)
        segment = audio[search_start:search_end]
        win = int((window_ms / 1000.0) * sr)
        if len(segment) < win:
            return start_idx, end_idx

        rms_values, zcr_values = [], []
        for i in range(0, len(segment) - win, win):
            window = segment[i : i + win]
            rms_values.append(np.sqrt(np.mean(window**2)))
            zcr_values.append(np.sum(np.abs(np.diff(np.signbit(window)))))

        rms_norm = np.array(rms_values) / (np.max(rms_values) + 1e-6)
        zcr_norm = np.array(zcr_values) / (np.max(zcr_values) + 1e-6)
        activity = rms_norm + zcr_norm * 0.3
        active = np.flatnonzero(activity > np.max(activity) * 0.04)
        if len(active) == 0:
            return start_idx, end_idx
        return search_start + active[0] * win, search_start + active[-1] * win + win

    def _find_pause(self, audio, word_sec, limit_sec, is_start=True, window_ms=5):
        """Find the quietest point near a word boundary, without crossing into
        the neighbouring word, so the cut lands in a real pause."""
        sr = self.sample_rate
        base = int(word_sec * sr)
        limit = int(limit_sec * sr)
        margin = int(0.15 * sr)
        if is_start:
            lo, hi = max(limit, base - margin), min(len(audio), base + int(0.05 * sr))
        else:
            lo, hi = max(0, base - int(0.05 * sr)), min(limit, base + margin)
        if lo >= hi:
            return base

        area = audio[lo:hi]
        win = int((window_ms / 1000.0) * sr)
        if len(area) < win:
            return base
        step = max(1, win // 2)
        candidates = [
            (np.sqrt(np.mean(area[i : i + win] ** 2)), i) for i in range(0, len(area) - win, step)
        ]
        if not candidates:
            return base
        _, best = min(candidates, key=lambda c: c[0])
        return lo + best + win // 2

    def _find_phrase_end(
        self, audio, word_end_sec, next_start_sec, search_ahead=0.40, sustain_ms=40, rel_thr=0.08
    ):
        """Place the end cut where energy drops *and stays* low after the last
        word, so the original word's tail does not play after the new phrase."""
        sr = self.sample_rate
        base = int(word_end_sec * sr)
        lo = max(0, base - int(0.05 * sr))
        hi = min(len(audio), int(next_start_sec * sr), base + int(search_ahead * sr))
        win = max(1, int(0.01 * sr))
        step = max(1, win // 2)
        if hi - lo < 2 * win:
            return min(base, len(audio))

        positions, rms = [], []
        for i in range(lo, hi - win, step):
            positions.append(i + win // 2)
            rms.append(self._rms(audio[i : i + win]))
        rms = np.array(rms)
        peak = float(rms.max())
        if peak < 1e-6:
            return positions[0]

        threshold = rel_thr * peak
        sustain = max(1, int((sustain_ms / 1000.0) * sr / step))
        for j in range(int(np.argmax(rms)), len(rms) - sustain):
            if np.all(rms[j : j + sustain] < threshold):
                return positions[j]
        return positions[int(np.argmin(rms))]
