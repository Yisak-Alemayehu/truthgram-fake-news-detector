"""
Function words (stopwords) that carry no meaning on their own.

Used to keep explanations readable: "Words pushing toward FAKE: ላይ, the, of"
tells a reader nothing. The model itself still sees every word.
"""

from __future__ import annotations

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.preprocess import normalize_amharic

_AMHARIC = """
ላይ ውስጥ ስር ጋር ጋራ እና ና ወይም ግን ነገር ግን ደግሞ ም ነው ናቸው ነበር ነበሩ ነኝ ነህ ነሽ ነን ናችሁ
ይህ ይህን ይህም ይህንን ይኸው ያ ያን ያንን ይሄ ይሄን እነዚህ እነዚያ እዚህ እዚያ እዚያው
ወደ ከ በ ለ የ እንደ እስከ ስለ ያለ ያለው ያሉ ያሉት የሆነ የሆኑ ሆኖ ሆነ ሆኗል ሲሆን ሲሆኑ ሲል
አለ አሉ አለው አላቸው ይሆናል ይሆን ሊሆን ይችላል ይገባል ነውና መሆኑን መሆኑ መሆን
እኔ አንተ አንቺ እሱ እሷ እሳቸው እኛ እናንተ እነሱ እርሱ እርሷ የእኛ የእነሱ
ሁሉ ሁሉም ሁሉንም ማንኛውም አንድ አንዳንድ ብዙ ሌላ ሌሎች ሌሎችም ብቻ ደግሞም እንዲሁም እንዲሁ
ምን ማን የት መቼ እንዴት ለምን ምንም ማንም
በኋላ በፊት ከዚህ ከዚያ በዚህ በዚያ ለዚህ ለዚያ የዚህ የዚያ በላይ በታች ውስጥም
እንጂ እንኳ እንኳን ቢሆንም ስለዚህ ስለሆነም ከዚህም ጭምር
""".split()

STOPWORDS: frozenset[str] = frozenset(
    {w.casefold() for w in ENGLISH_STOP_WORDS} | {normalize_amharic(w) for w in _AMHARIC}
)


def is_uninformative(term: str) -> bool:
    """True for stopwords, numbers, single characters, and phrases made only of those."""
    words = term.casefold().split()
    if not words:
        return True
    return all(w in STOPWORDS or w.isdigit() or len(w) < 2 for w in words)
