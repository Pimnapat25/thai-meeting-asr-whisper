"""WER/CER for Thai transcripts."""

from __future__ import annotations

import jiwer
from pythainlp.tokenize import word_tokenize


def retokenise_thai(text: str, engine: str = "newmm") -> str:
    """Remove existing spaces and re-segment Thai text into space-separated words."""
    words = word_tokenize(text.replace(" ", ""), engine=engine, keep_whitespace=False)
    return " ".join(words)


def wer_cer(
    references: list[str], hypotheses: list[str], thai_retokenise: bool = False
) -> dict[str, float]:
    """Corpus-level WER and CER in percent.

    The labels are already word-segmented with spaces, so by default words are the
    space-separated tokens (as in my notebooks). With ``thai_retokenise`` both sides are
    re-segmented with PyThaiNLP first, so the score does not depend on where the model put
    spaces. Pairs with an empty reference are skipped.
    """
    pairs = [(r, h) for r, h in zip(references, hypotheses, strict=True) if r.strip()]
    if not pairs:
        raise ValueError("No non-empty references to score.")
    refs = [r for r, _ in pairs]
    hyps = [h for _, h in pairs]
    if thai_retokenise:
        refs = [retokenise_thai(r) for r in refs]
        hyps = [retokenise_thai(h) for h in hyps]
    return {
        "wer": 100.0 * jiwer.wer(refs, hyps),
        "cer": 100.0 * jiwer.cer(refs, hyps),
        "n_utterances": float(len(pairs)),
    }
