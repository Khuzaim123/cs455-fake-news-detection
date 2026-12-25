"""
fakenews_core.py
Shared code for the CS455 Fake News Detection project:
text cleaning, vocabulary, PyTorch dataset, and the CNN / LSTM / BiLSTM models.

Used by both the Colab notebook (training) and app.py (Streamlit web app),
so that the app pre-processes text exactly the same way as during training.
"""
import json
import re
from collections import Counter
from functools import lru_cache

import torch
import torch.nn as nn
from torch.utils.data import Dataset

PAD_TOKEN, UNK_TOKEN = "<pad>", "<unk>"
PAD_IDX, UNK_IDX = 0, 1

# --------------------------------------------------------------------------
# 1. Text cleaning
# --------------------------------------------------------------------------
# ISOT "True" articles almost all start with a Reuters dateline such as
# "WASHINGTON (Reuters) - ". If we leave it in, a model can learn the word
# "reuters" instead of learning anything about the news itself (data leakage).
_REUTERS_PREFIX = re.compile(r"^.{0,120}?\(reuters\)\s*-\s*", re.IGNORECASE)
# Many ISOT "Fake" articles end with an image credit like "Featured image via ...":
# another source-specific give-away that is not about the content.
_FEATURED_IMG = re.compile(r"featured image (via|by|from).*$", re.IGNORECASE | re.DOTALL)
_URL = re.compile(r"https?://\S+|www\.\S+|pic\.twitter\.com/\S+|bit\.ly/\S+")
_MENTION = re.compile(r"@\w+")
_HTML = re.compile(r"<[^>]+>")
_NON_ALPHA = re.compile(r"[^a-z\s]")
_SPACES = re.compile(r"\s+")

_STOPWORDS = None
_LEMMATIZER = None


def _get_stopwords():
    global _STOPWORDS
    if _STOPWORDS is None:
        import nltk
        try:
            from nltk.corpus import stopwords
            _STOPWORDS = set(stopwords.words("english"))
        except LookupError:
            nltk.download("stopwords", quiet=True)
            from nltk.corpus import stopwords
            _STOPWORDS = set(stopwords.words("english"))
        # keep negations: they can change the meaning of a sentence
        _STOPWORDS -= {"no", "not", "nor", "against"}
    return _STOPWORDS


def _get_lemmatizer():
    global _LEMMATIZER
    if _LEMMATIZER is None:
        import nltk
        for pkg in ("wordnet", "omw-1.4"):
            try:
                nltk.data.find(f"corpora/{pkg}")
            except LookupError:
                nltk.download(pkg, quiet=True)
        from nltk.stem import WordNetLemmatizer
        # cache results: the same words repeat millions of times across articles
        _LEMMATIZER = lru_cache(maxsize=200_000)(WordNetLemmatizer().lemmatize)
    return _LEMMATIZER


def clean_text(text, remove_stopwords=False, lemmatize=False):
    """Remove leaky prefixes, URLs, symbols and punctuation, then lowercase.

    Returns a list of tokens (words).
    """
    if not isinstance(text, str):
        return []
    text = _REUTERS_PREFIX.sub("", text.strip())
    text = _FEATURED_IMG.sub("", text)
    text = text.lower()
    text = _URL.sub(" ", text)
    text = _MENTION.sub(" ", text)
    text = _HTML.sub(" ", text)
    text = text.replace("reuters", " ")
    text = _NON_ALPHA.sub(" ", text)          # strip punctuation, digits, symbols
    text = _SPACES.sub(" ", text).strip()
    tokens = text.split()                     # tokenisation
    if remove_stopwords:
        sw = _get_stopwords()
        tokens = [t for t in tokens if t not in sw]
    if lemmatize:
        lem = _get_lemmatizer()
        tokens = [lem(t) for t in tokens]
    return tokens


# --------------------------------------------------------------------------
# 2. Vocabulary: word -> integer id
# --------------------------------------------------------------------------
class Vocab:
    def __init__(self, itos):
        self.itos = list(itos)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    @classmethod
    def build(cls, token_lists, max_size=30000, min_freq=2):
        counter = Counter()
        for toks in token_lists:
            counter.update(toks)
        words = [w for w, c in counter.most_common(max_size) if c >= min_freq]
        return cls([PAD_TOKEN, UNK_TOKEN] + words)

    def __len__(self):
        return len(self.itos)

    def encode(self, tokens, max_len):
        """Map tokens to ids, truncate to max_len and pad with PAD_IDX.

        Returns (ids, true_length). true_length is at least 1 so the LSTM never
        receives an empty sequence.
        """
        ids = [self.stoi.get(t, UNK_IDX) for t in tokens[:max_len]]
        length = max(len(ids), 1)
        ids = ids + [PAD_IDX] * (max_len - len(ids))
        return ids, length

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.itos, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))


# --------------------------------------------------------------------------
# 3. PyTorch Dataset
# --------------------------------------------------------------------------
class NewsDataset(Dataset):
    def __init__(self, token_lists, labels, vocab, max_len):
        encoded = [vocab.encode(t, max_len) for t in token_lists]
        self.x = torch.tensor([e[0] for e in encoded], dtype=torch.long)
        self.lengths = torch.tensor([e[1] for e in encoded], dtype=torch.long)
        self.y = torch.tensor(list(labels), dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.lengths[i], self.y[i]


# --------------------------------------------------------------------------
# 4. Models. Each outputs one logit per article (>0 means "Fake").
# --------------------------------------------------------------------------
class TextCNN(nn.Module):
    """Kim (2014) style CNN: parallel 1-D convolutions with different
    filter widths act as n-gram detectors, followed by max-over-time pooling."""

    def __init__(self, vocab_size, embed_dim=128, num_filters=100,
                 filter_sizes=(3, 4, 5), dropout=0.5, **_):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.convs = nn.ModuleList(
            [nn.Conv1d(embed_dim, num_filters, k) for k in filter_sizes])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(filter_sizes), 1)

    def forward(self, x, lengths=None):
        emb = self.embedding(x).transpose(1, 2)              # (B, E, L)
        pooled = [torch.relu(conv(emb)).max(dim=2).values for conv in self.convs]
        h = self.dropout(torch.cat(pooled, dim=1))
        return self.fc(h).squeeze(1)


class LSTMClassifier(nn.Module):
    """(Bi)LSTM over the word embeddings. Packed sequences make the LSTM stop
    at the real end of each article instead of reading padding."""

    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, num_layers=1,
                 bidirectional=False, dropout=0.5, **_):
        super().__init__()
        self.bidirectional = bidirectional
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers,
                            batch_first=True, bidirectional=bidirectional,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.fc = nn.Linear(out_dim, 1)

    def forward(self, x, lengths):
        emb = self.dropout(self.embedding(x))
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        if self.bidirectional:
            h = torch.cat([h_n[-2], h_n[-1]], dim=1)   # last forward + backward state
        else:
            h = h_n[-1]
        return self.fc(self.dropout(h)).squeeze(1)


def build_model(model_type, vocab_size, **hp):
    model_type = model_type.lower()
    if model_type == "cnn":
        return TextCNN(vocab_size, **hp)
    if model_type == "lstm":
        return LSTMClassifier(vocab_size, bidirectional=False, **hp)
    if model_type == "bilstm":
        return LSTMClassifier(vocab_size, bidirectional=True, **hp)
    raise ValueError(f"Unknown model type: {model_type}")


MODEL_KEYS = ("cnn", "lstm", "bilstm")


def load_artifacts(art_dir="artifacts"):
    """Load config.json, vocab.json and every trained model (.pt) on CPU.

    Returns (config, vocab, {model_key: model}). Used by app.py and api.py.
    """
    import os
    with open(os.path.join(art_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    vocab = Vocab.load(os.path.join(art_dir, "vocab.json"))
    models = {}
    for key in MODEL_KEYS:
        path = os.path.join(art_dir, f"{key}.pt")
        if not os.path.exists(path):
            continue
        m = build_model(key, len(vocab), **cfg["models"][key]["hparams"])
        m.load_state_dict(torch.load(path, map_location="cpu"))
        m.eval()
        models[key] = m
    return cfg, vocab, models


# --------------------------------------------------------------------------
# 5. Inference helper (used by the notebook demo and the Streamlit app)
# --------------------------------------------------------------------------
@torch.no_grad()
def predict_proba_fake(model, vocab, text, max_len, remove_stopwords=False,
                       lemmatize=False, device="cpu"):
    """Probability (0-1) that the text is FAKE news."""
    model.eval()
    tokens = clean_text(text, remove_stopwords, lemmatize)
    ids, length = vocab.encode(tokens, max_len)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    lengths = torch.tensor([length], dtype=torch.long)
    return torch.sigmoid(model(x, lengths)).item()
