"""Thai transcript normalisation applied to predictions before submission."""

from __future__ import annotations

import string

# Character fixes: zero-width/non-breaking spaces, Thai vowels typed as two code points,
# and typographic dashes/quotes mapped to ASCII.
_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("\u200b", " "),
    ("\xa0", " "),
    ("\u0e40\u0e40", "\u0e41"),  # sara e + sara e -> sara ae
    ("\u0e4d\u0e32", "\u0e33"),  # nikhahit + sara aa -> sara am
    ("\u0e33\u0e49", "\u0e49\u0e33"),  # sara am + mai tho -> mai tho + sara am
    ("\u0e4d\u0e48\u0e32", "\u0e48\u0e33"),  # nikhahit + mai ek + sara aa -> mai ek + sara am
    ("\u2014", "-"),
    ("\u2013", "-"),
    ("\u2212", "-"),
    ("\u2019", "'"),
    ("\u2018", "'"),
    ("\u201d", '"'),
    ("\u201c", '"'),
)
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def normalise_thai(text: str, remove_punctuation: bool = True) -> str:
    """Apply character fixes, optionally drop ASCII punctuation, and collapse whitespace."""
    for old, new in _REPLACEMENTS:
        text = text.replace(old, new)
    if remove_punctuation:
        text = text.translate(_PUNCT_TABLE)
    return " ".join(text.split())
