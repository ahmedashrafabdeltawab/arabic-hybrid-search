"""Arabic text normalisation and tokenisation for lexical search."""

import re
from functools import lru_cache

_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_TOKEN = re.compile(r"\w+", re.UNICODE)
_LETTERS = str.maketrans("أإآٱىةؤئ", "اااايهوي")
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_ARTICLES = ("وال", "بال", "كال", "فال", "ال", "لل")
_SUFFIXES = ("ها", "ان", "ات", "ون", "ين", "يه", "ه", "ي")


def normalize(text: str) -> str:
    """Remove diacritics and tatweel, and unify letters that writers interchange."""
    return _DIACRITICS.sub("", text).translate(_LETTERS).translate(_DIGITS).lower()


@lru_cache(maxsize=500_000)
def light_stem(token: str) -> str:
    """Light10-style stemmer (Larkey et al., 2007); expects normalised input.

    It only strips frequent affixes and always leaves at least two letters.
    """
    if token.startswith("و") and len(token) > 3:
        token = token[1:]
    for article in _ARTICLES:
        if token.startswith(article) and len(token) >= len(article) + 2:
            token = token[len(article) :]
            break
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) >= len(suffix) + 2:
            token = token[: -len(suffix)]
    return token


def tokenize_raw(text: str) -> list[str]:
    """Baseline tokeniser: split on word boundaries only."""
    return _TOKEN.findall(text.lower())


def tokenize_arabic(text: str) -> list[str]:
    """Arabic-aware tokeniser: normalise first, then stem.

    Normalising first matters: a stemmer that strips only the correct suffix "ة"
    would stem القاهرة but not its common misspelling القاهره.
    """
    return [light_stem(token) for token in _TOKEN.findall(normalize(text))]
