import pytest

from familyfriend.transcript import (
    censored_tokens,
    censored_transcript,
    fixed_intervals,
    group_into_phrases,
    normalize_word,
    transcript_report,
)


def make_words(text, gap=0.1, length=0.3):
    words, t = [], 0.0
    for token in text.split():
        words.append({"word": token, "start": round(t, 3), "end": round(t + length, 3)})
        t += length + gap
    return words


WORDS = make_words("Oh damn, the printer broke. What a shitty day.")
# 0 Oh, 1 damn, 2 the, 3 printer, 4 broke. 5 What 6 a 7 shitty 8 day.


def interval(i, replacement=None, label="dictionary_match"):
    w = WORDS[i]
    return {
        "start": w["start"],
        "end": w["end"],
        "word": w["word"].strip(",."),
        "replacement": replacement,
        "label": label,
        "score": 1.0,
    }


def test_normalize_word():
    assert normalize_word(" Damn!, ") == "damn"
    assert normalize_word("half-assed.") == "half-assed"


def test_phrases_break_at_sentence_ends():
    phrases = group_into_phrases(WORDS)
    assert [len(p) for p in phrases] == [5, 4]


def test_beep_and_clone_tokens_are_one_per_word():
    beep = censored_tokens(WORDS, [interval(1), interval(7)], "beep")
    assert len(beep) == len(WORDS)
    assert [t["kind"] for t in beep].count("beep") == 2
    assert beep[1] == {"text": None, "kind": "beep", "original": "damn,"}

    clone = censored_tokens(WORDS, [interval(1, "darn"), interval(7)], "clone")
    assert clone[1]["kind"] == "swap" and clone[1]["text"] == "darn,"  # keeps the comma
    # No synonym: the clone mode says "bleep", and the transcript says so too.
    assert clone[7]["kind"] == "swap" and clone[7]["text"] == "bleep"


def test_rewrite_tokens_carry_their_region():
    region = {
        "start": WORDS[5]["start"],
        "end": WORDS[8]["end"],
        "word": "What a shitty day.",
        "replacement": "What a lovely day.",
        "label": "contextual_rewrite",
        "score": 1.0,
    }
    tokens = censored_tokens(WORDS, [region], "rewrite")
    assert len(tokens) == 6
    assert tokens[-1] == {
        "text": "What a lovely day.",
        "kind": "rewrite",
        "original": "What a shitty day.",
        "region": 0,
    }
    assert "[WHAT A LOVELY DAY.]" in censored_transcript(WORDS, [region], "rewrite")


def test_report_has_both_transcripts():
    report = transcript_report(WORDS, [interval(1)], "beep")
    assert report.startswith("=== ORIGINAL TRANSCRIPT ===\nOh damn,")
    assert "=== CENSORED TRANSCRIPT (BEEP) ===\nOh [BEEP] the printer" in report


def test_fixes_add_and_remove_words():
    old = [interval(1, "darn"), interval(7, "lousy")]
    dictionary = {"printer": "machine"}
    fixed = fixed_intervals(WORDS, old, "clone", [3, 7, 8], dictionary)
    assert [f["word"] for f in fixed] == ["printer", "shitty", "day"]
    assert fixed[0]["replacement"] == "machine" and fixed[0]["label"] == "manual"
    assert fixed[1] is old[1]  # kept as it was
    assert fixed[2]["replacement"] is None  # no synonym: "bleep"
    assert fixed_intervals(WORDS, old, "beep", [4], dictionary)[0]["replacement"] is None


def test_fixes_keep_chosen_rewrites():
    regions = [{"start": 0.0, "end": 1.0}, {"start": 2.0, "end": 3.0}]
    assert fixed_intervals(WORDS, regions, "rewrite", [1], {}) == [regions[1]]
    assert fixed_intervals(WORDS, regions, "rewrite", [], {}) == []


@pytest.mark.parametrize(("mode", "selection"), [("beep", [99]), ("rewrite", [3]), ("beep", [-1])])
def test_fixes_reject_unknown_indices(mode, selection):
    with pytest.raises(ValueError):
        fixed_intervals(WORDS, [], mode, selection, {})
