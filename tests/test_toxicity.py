"""Dictionary matching and LLM-output clean-up; no models are loaded."""

from familyfriend.toxicity import ToxicCensor
from familyfriend.wordlist import parse_word_list

WORDS = [
    {"word": w, "start": i * 0.5, "end": i * 0.5 + 0.4}
    for i, w in enumerate(["What", "a", "badass,", "damn", "car.", "Ass", "kicked!"])
]


def found(censor, with_synonyms=True):
    return [(t["word"], t["replacement"]) for t in censor.find_profanity(WORDS, with_synonyms)]


def test_builtin_dictionary():
    assert found(ToxicCensor()) == [("damn", "darn"), ("Ass", "butt")]
    assert found(ToxicCensor(), with_synonyms=False) == [("damn", None), ("Ass", None)]


def test_your_words_add_and_allow():
    words = parse_word_list("badass = awesome\n!ass")
    censor = ToxicCensor(dictionary=words.dictionary())
    assert found(censor) == [("badass", "awesome"), ("damn", "darn")]


def test_llm_output_clean_up_keeps_punctuation():
    censor = ToxicCensor(dictionary=parse_word_list("frick").dictionary())
    assert censor._swap_dictionary_words('"Damn!" said the frick, fine.') == (
        '"darn!" said the bleep, fine.'
    )
