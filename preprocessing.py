"""Shared preprocessing for training (notebook) and serving (Streamlit). Single source of truth."""
import re
import string
from collections import Counter

from sklearn.base import BaseEstimator, TransformerMixin

_LEET = str.maketrans({'0': 'o', '1': 'i', '3': 'e', '4': 'a', '5': 's', '7': 't'})
_ORDINAL = re.compile(r'^\d+(st|nd|rd|th)$')
_URL = re.compile(r'https?://\S+|www\.\S+')
_MENTION = re.compile(r'(?<!\w)@\w+')          # only real @mentions, not the @ inside "b@bi"
_HASHTAG = re.compile(r'#(\w+)')
_USER_TAG = re.compile(r'<user>')        # dataset anonymisation placeholder
_REP3 = re.compile(r'(.)\1{2,}')
_MASK = set('*@$!')
_EDGE = ''.join(c for c in string.punctuation if c not in '*@$')


def decode_leetspeak(word: str) -> str:
    """Decode numeric leetspeak only for mixed letter/digit tokens whose digits are all leet digits."""
    if _ORDINAL.match(word):
        return word
    letters = sum(c.isalpha() for c in word)
    digit_chars = [c for c in word if c.isdigit()]
    if letters >= 2 and digit_chars and len(digit_chars) <= letters and all(c in '013457' for c in digit_chars):
        return word.translate(_LEET)
    return word


def normalise_token(word: str, slang_dict: dict, known: dict) -> str:
    """Slang lookup -> leetspeak -> de-lengthening, preferring forms that exist in the training vocabulary."""
    if word in slang_dict:
        return slang_dict[word]
    w = decode_leetspeak(word)
    if w != word and w not in slang_dict and w not in known:
        w = word                        # decoded form is not a known word (e.g. mp3 -> mpe): keep original
    if w in slang_dict:
        return slang_dict[w]
    w2 = _REP3.sub(r'\1\1', w)          # gooood -> good
    if w2 in slang_dict:
        return slang_dict[w2]
    if w2 in known:
        return w2
    w1 = _REP3.sub(r'\1', w)            # bodohhh -> bodoh
    if w1 in slang_dict:
        return slang_dict[w1]
    if w1 in known:
        return w1
    return w2


def build_vocab_counts(texts, min_count: int = 3) -> dict:
    """Frequent alphabetic tokens of the TRAINING corpus (used for unmasking and de-lengthening)."""
    c = Counter()
    for t in texts:
        t = _MENTION.sub(' ', _URL.sub(' ', str(t).lower()))
        t = _HASHTAG.sub(r'\1', t)
        c.update(tok for tok in re.sub(r'[^a-z0-9\s]', ' ', t).split() if tok.isalpha())
    return {w: n for w, n in c.items() if n >= min_count and len(w) >= 2}


def build_by_len(vocab_counts: dict, min_len: int = 3) -> dict:
    by_len = {}
    for w, n in sorted(vocab_counts.items(), key=lambda kv: -kv[1]):
        if len(w) >= min_len:
            by_len.setdefault(len(w), []).append(w)
    return by_len


def unmask_token(tok: str, by_len: dict) -> str:
    """Resolve symbol-masked words (f*ck, sl*t, b@bi) to the most frequent matching training-vocabulary word."""
    core = tok.strip(_EDGE)
    if len(core) < 3:
        return tok
    n_mask = sum(c in _MASK for c in core)
    if n_mask == 0 or n_mask > len(core) // 2 or sum(c.isalpha() for c in core) < 2:
        return tok
    for cand in by_len.get(len(core), ()):
        if all(m in _MASK or m == c for m, c in zip(core, cand)):
            return cand
    return tok


def preprocess_text(text, slang_dict: dict, known: dict, by_len: dict, drop_user_tag: bool = False) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    if drop_user_tag:
        text = _USER_TAG.sub(' ', text)
    text = _URL.sub(' ', text)
    text = _MENTION.sub(' ', text)
    text = _HASHTAG.sub(r'\1', text)
    text = ' '.join(unmask_token(t, by_len) for t in text.split())   # BEFORE punctuation stripping
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return ' '.join(normalise_token(w, slang_dict, known) for w in text.split())


def minimal_preprocess(text, drop_user_tag: bool = False) -> str:
    """Baseline for the RO1 ablation: lower-case + punctuation stripping only (same <user> handling as the full pipeline)."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    if drop_user_tag:
        text = _USER_TAG.sub(' ', text)
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9\s]', ' ', text)).strip()


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """Stateless-at-fit sklearn transformer so preprocessing is pickled INSIDE the model pipeline."""

    def __init__(self, slang_dict=None, vocab_counts=None, drop_user_tag=False):
        self.slang_dict = slang_dict
        self.vocab_counts = vocab_counts
        self.drop_user_tag = drop_user_tag

    def _build(self):
        self.slang_dict_ = dict(self.slang_dict or {})
        self.known_ = dict(self.vocab_counts or {})
        self.by_len_ = build_by_len(self.known_)
        return self

    def fit(self, X=None, y=None):
        return self._build()

    def transform(self, X):
        if not hasattr(self, 'by_len_'):
            self._build()
        return [preprocess_text(t, self.slang_dict_, self.known_, self.by_len_, self.drop_user_tag) for t in X]
