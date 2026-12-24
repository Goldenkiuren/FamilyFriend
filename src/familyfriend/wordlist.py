"""Your own words, on top of the built-in dictionary (familyfriend.synonyms).

The same text format is typed into the viewer and read by ``--words``. One entry
per line:

    badass = awesome     censor "badass"; the clone mode says "awesome"
    frick                censor "frick"; the clone mode says "bleep"
    !ass                 never censor "ass" (a donkey), though it is in the dictionary
    # a comment

Entries are single words (hyphens are fine) and match case-insensitively. They
apply to the beep and clone modes and to the clean-up pass over the rewrite
mode's LLM output; the rewrite mode's toxicity check is RoBERTa's alone.
"""

from dataclasses import dataclass, field

from familyfriend.synonyms import TOXIC_SYNONYMS
from familyfriend.transcript import normalize_word

MAX_ENTRIES = 500
MAX_LENGTH = 40


@dataclass(frozen=True)
class WordList:
    censor: dict = field(default_factory=dict)  # word -> replacement, or None
    allow: frozenset = frozenset()

    def __len__(self):
        return len(self.censor) + len(self.allow)

    def dictionary(self, base=TOXIC_SYNONYMS):
        """The built-in dictionary with these words added and the allowed ones removed."""
        merged = {**base, **self.censor}
        return {word: swap for word, swap in merged.items() if word not in self.allow}


def parse_word_list(text):
    """Parse the format above. Raises ValueError naming the first bad line."""
    censor, allow = {}, set()
    for number, raw in enumerate((text or "").splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        allowed = line.startswith("!")
        if allowed:
            line = line[1:]
        word, _, replacement = line.partition("=")
        word, replacement = normalize_word(word), " ".join(replacement.split())
        if not word or " " in word:
            raise ValueError(f"line {number}: put one word per line")
        if len(word) > MAX_LENGTH or len(replacement) > MAX_LENGTH:
            raise ValueError(f"line {number}: keep words under {MAX_LENGTH} characters")
        if allowed:
            if replacement:
                raise ValueError(f"line {number}: an allowed word (!) takes no replacement")
            allow.add(word)
            censor.pop(word, None)
        else:
            censor[word] = replacement or None
            allow.discard(word)
        if len(censor) + len(allow) > MAX_ENTRIES:
            raise ValueError(f"at most {MAX_ENTRIES} words")
    return WordList(censor, frozenset(allow))
