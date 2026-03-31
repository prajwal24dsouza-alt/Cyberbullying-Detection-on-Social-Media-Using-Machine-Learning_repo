"""
preprocessing.py
----------------
Text cleaning and normalisation pipeline for social media posts.

Cleaning steps:
    1. Lowercase conversion
    2. URL removal
    3. @mention removal
    4. Hashtag symbol removal (keeps the word)
    5. Emoji / non-ASCII removal
    6. Punctuation & number removal
    7. Tokenisation
    8. Stopword removal
    9. Lemmatisation
"""

import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# ── Ensure NLTK data is available ─────────────────────────────────────────────
import ssl
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

for resource in ("punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"):
    try:
        nltk.download(resource, quiet=True)
    except Exception:
        pass

_STOP_WORDS = set(stopwords.words("english"))
_LEMMATIZER = WordNetLemmatizer()

# Pre-compiled regex patterns for efficiency
_RE_URL = re.compile(r"https?://\S+|www\.\S+")
_RE_MENTION = re.compile(r"@\w+")
_RE_HASHTAG = re.compile(r"#")
_RE_EMOJI = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F680-\U0001F6FF"  # transport & map
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "]+",
    flags=re.UNICODE,
)
_RE_NON_ALPHA = re.compile(r"[^a-z\s]")
_RE_WHITESPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Apply the full cleaning pipeline to a single text string."""
    text = text.lower()
    text = _RE_URL.sub("", text)
    text = _RE_MENTION.sub("", text)
    text = _RE_HASHTAG.sub("", text)
    text = _RE_EMOJI.sub("", text)
    text = _RE_NON_ALPHA.sub(" ", text)
    text = _RE_WHITESPACE.sub(" ", text).strip()

    tokens = word_tokenize(text)
    tokens = [_LEMMATIZER.lemmatize(t) for t in tokens if t not in _STOP_WORDS and len(t) > 1]
    return " ".join(tokens)


def clean_series(series):
    """Apply *clean_text* to a pandas Series."""
    return series.apply(clean_text)
