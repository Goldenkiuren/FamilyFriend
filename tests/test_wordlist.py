import pytest

from familyfriend.synonyms import TOXIC_SYNONYMS
from familyfriend.wordlist import MAX_LENGTH, WordList, parse_word_list


def test_parses_words_replacements_allows_and_comments():
    words = parse_word_list(
        """
        Badass = awesome   # a comment
        frick
        !Hell!
        # only a comment
        gosh   =   oh   my
        """
    )
    assert words.censor == {"badass": "awesome", "frick": None, "gosh": "oh my"}
    assert words.allow == {"hell"}
    assert len(words) == 4


def test_later_lines_win():
    words = parse_word_list("hell\n!hell\nheck\n!heck\nheck = hey")
    assert words.censor == {"heck": "hey"}
    assert words.allow == {"hell"}


def test_dictionary_adds_and_removes_words():
    dictionary = parse_word_list("badass = awesome\n!ass").dictionary()
    assert dictionary["badass"] == "awesome"
    assert "ass" in TOXIC_SYNONYMS and "ass" not in dictionary
    assert dictionary["damn"] == TOXIC_SYNONYMS["damn"]


def test_empty_list_is_the_builtin_dictionary():
    assert WordList().dictionary() == TOXIC_SYNONYMS
    assert parse_word_list("") == WordList()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("son of a = gun", "line 1: put one word per line"),
        ("ok\n= nothing", "line 2: put one word per line"),
        ("!hell = heck", "takes no replacement"),
        ("x" * (MAX_LENGTH + 1), f"under {MAX_LENGTH} characters"),
    ],
)
def test_bad_lines_name_the_line(text, message):
    with pytest.raises(ValueError, match=message):
        parse_word_list(text)


def test_too_many_entries():
    with pytest.raises(ValueError, match="at most"):
        parse_word_list("\n".join(f"word{i}" for i in range(501)))
