"""Pure helpers over Whisper word lists (no models, no GPU).

A *word* is a dict ``{"word": str, "start": float, "end": float}`` with times in
seconds. An *interval* is a censoring decision produced by
:mod:`familyfriend.toxicity`: ``{"start", "end", "word", "replacement", "label",
"score"}``.
"""

import string

from familyfriend.config import CLONE_FALLBACK, MODE_BEEP, MODE_REWRITE

SENTENCE_END = (".", "!", "?")
STRIP_CHARS = string.punctuation + " \t\n\r"


def normalize_word(token):
    """Lowercase, without surrounding punctuation: the form dictionary keys use."""
    return token.strip(STRIP_CHARS).lower()


def respell(token, replacement):
    """``replacement`` with the punctuation around ``token``: ("damn,", "darn") -> "darn,"."""
    lead = token[: len(token) - len(token.lstrip(STRIP_CHARS))]
    trail = token[len(token.rstrip(STRIP_CHARS)) :]
    return lead + replacement + trail


def join_words(words):
    return " ".join(w["word"] for w in words).strip()


def group_into_phrases(words, pause_threshold=0.5, max_duration=9.0):
    """Split a word list into phrases at pauses, sentence punctuation, or once a
    phrase reaches ``max_duration`` seconds."""
    phrases = []
    current = []
    for i, w in enumerate(words):
        current.append(w)
        is_last = i == len(words) - 1
        if is_last:
            should_break = True
        else:
            gap = words[i + 1]["start"] - w["end"]
            duration = w["end"] - current[0]["start"]
            should_break = (
                gap > pause_threshold
                or w["word"].strip().endswith(SENTENCE_END)
                or duration >= max_duration
            )
        if should_break:
            phrases.append(current)
            current = []
    return phrases


def interval_key(seconds):
    """Key used to match an interval back to the Whisper word it came from."""
    return round(seconds, 2)


def censored_tokens(words, intervals, mode):
    """The transcript as it sounds after censoring, as a list of tokens.

    Each token is ``{"text", "kind", "original"}`` where ``kind`` is ``"word"``
    (untouched), ``"beep"``, ``"swap"`` (dictionary synonym) or ``"rewrite"``
    (one LLM rewrite standing in for a whole region). ``original`` is what was
    said, for every kind but ``"word"``. Rewrite tokens also carry ``region``,
    the index of their interval.

    For the beep and clone modes there is one token per word, in order."""
    if mode == MODE_REWRITE:
        return _rewrite_tokens(words, intervals)

    by_start = {interval_key(t["start"]): t for t in intervals}
    tokens = []
    for w in words:
        hit = by_start.get(interval_key(w["start"]))
        if hit is None:
            tokens.append({"text": w["word"], "kind": "word", "original": None})
        elif mode == MODE_BEEP:
            tokens.append({"text": None, "kind": "beep", "original": w["word"]})
        else:
            swap = respell(w["word"], hit.get("replacement") or CLONE_FALLBACK)
            tokens.append({"text": swap, "kind": "swap", "original": w["word"]})
    return tokens


def _rewrite_tokens(words, intervals, tolerance=0.1):
    """Each rewritten region becomes one token in place of its words."""
    tokens = []
    i = 0
    while i < len(words):
        w = words[i]
        index = next(
            (
                k
                for k, t in enumerate(intervals)
                if w["start"] >= t["start"] - tolerance and w["end"] <= t["end"] + tolerance
            ),
            None,
        )
        if index is None:
            tokens.append({"text": w["word"], "kind": "word", "original": None})
            i += 1
            continue
        region = intervals[index]
        replaced = []
        while i < len(words) and words[i]["end"] <= region["end"] + tolerance:
            replaced.append(words[i])
            i += 1
        tokens.append(
            {
                "text": region["replacement"],
                "kind": "rewrite",
                "original": join_words(replaced),
                "region": index,
            }
        )
    return tokens


def censored_transcript(words, intervals, mode):
    """Plain-text version of :func:`censored_tokens`, as saved next to the audio."""
    out = []
    for token in censored_tokens(words, intervals, mode):
        if token["kind"] == "word":
            out.append(token["text"])
        elif token["kind"] == "beep":
            out.append("[BEEP]")
        elif token["kind"] == "swap":
            out.append(token["text"].upper())
        else:
            out.append(f"[{token['text'].upper()}]")
    return " ".join(out)


def transcript_report(words, intervals, mode):
    """The text saved next to each censored file: the original, then the censored version."""
    return (
        f"=== ORIGINAL TRANSCRIPT ===\n{join_words(words)}\n\n"
        f"=== CENSORED TRANSCRIPT ({mode.upper()}) ===\n"
        f"{censored_transcript(words, intervals, mode)}\n"
    )


def fixed_intervals(words, intervals, mode, selection, dictionary):
    """Intervals after fixes by hand, for re-rendering without re-analysis.

    For the beep and clone modes ``selection`` is the indices of the words to
    censor: words censored before keep their interval, new ones get the
    dictionary's synonym (if any). For the rewrite mode it is the indices of the
    rewritten regions to keep; the others are restored to the original speech."""
    picked = sorted(set(selection))
    if mode == MODE_REWRITE:
        if any(not 0 <= k < len(intervals) for k in picked):
            raise ValueError("unknown rewrite region")
        return [intervals[k] for k in picked]

    if any(not 0 <= i < len(words) for i in picked):
        raise ValueError("unknown word")
    by_start = {interval_key(t["start"]): t for t in intervals}
    out = []
    for i in picked:
        w = words[i]
        old = by_start.get(interval_key(w["start"]))
        if old is not None:
            out.append(old)
            continue
        clean = w["word"].strip(STRIP_CHARS)
        out.append(
            {
                "start": w["start"],
                "end": w["end"],
                "word": clean,
                "replacement": None if mode == MODE_BEEP else dictionary.get(clean.lower()),
                "label": "manual",
                "score": 1.0,
            }
        )
    return out
