"""
Inference for the HC3 human-vs-ChatGPT detectors trained in notebooks 02c (RNN/LSTM, v3) and 03 (BERT/RoBERTa).

    from hc3_detect import load_detector
    det = load_detector("roberta_raw", checkpoint_root="/content/drive/MyDrive/dl_task2/runs/final")
    det.predict("Some text ...")
    # {'model': 'roberta_raw', 'label': 'AI', 'prob_ai': 0.98, 'threshold': 0.5, 'note': '...'}

The returned probability is the model's estimate on HC3-style text. It is not proof of authorship.
"""
import json
import os
import re
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

THRESHOLD = 0.5
NOTE = ("A classifier score, not proof of authorship. Trained on HC3 (2022 ChatGPT vs human answers); "
        "accuracy on other AI models, topics or writing styles is unknown.")

# The eight final models, selected on validation accuracy (paths relative to checkpoint_root = runs/final).
MODELS = {
    "rnn_raw":      dict(kind="recurrent", cell="rnn",  version="raw",  run="v3_pooling_reg/rnn_raw_lr0.001_h256"),
    "rnn_prep":     dict(kind="recurrent", cell="rnn",  version="prep", run="v3_pooling_reg/rnn_prep_lr0.001_h128"),
    "lstm_raw":     dict(kind="recurrent", cell="lstm", version="raw",  run="v3_pooling_reg/lstm_raw_lr0.001_h256"),
    "lstm_prep":    dict(kind="recurrent", cell="lstm", version="prep", run="v3_pooling_reg/lstm_prep_lr0.001_h256"),
    "bert_raw":     dict(kind="frozen",     hf="bert-base-cased", version="raw",  run="bert/stage1_raw_required_lr0.0003_do0.3"),
    "bert_prep":    dict(kind="fine-tuned", hf="bert-base-cased", version="prep", run="bert/stage2_prep_enclr5e-05"),
    "roberta_raw":  dict(kind="fine-tuned", hf="roberta-base",    version="raw",  run="roberta/stage2_raw_enclr2e-05"),
    "roberta_prep": dict(kind="fine-tuned", hf="roberta-base",    version="prep", run="roberta/stage2_prep_enclr2e-05"),
}
MAX_LEN_TRANSFORMER = {"raw": 512, "prep": 256}


# ---------------------------------------------------------------- preprocessing (identical to notebook 01)
_PREP = {}

def _nltk():
    if not _PREP:
        import nltk
        for pkg in ["stopwords", "wordnet", "omw-1.4", "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"]:
            nltk.download(pkg, quiet=True)
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
        from nltk import pos_tag
        _PREP.update(stop=set(stopwords.words("english")), lemma=WordNetLemmatizer(), pos_tag=pos_tag)
    return _PREP

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_CONTRACTION_SPLIT = re.compile(r"\s+(n't|'s|'m|'re|'ve|'ll|'d)\b", re.IGNORECASE)
_POS_MAP = {"J": "a", "V": "v", "N": "n", "R": "r"}

def preprocess(text):
    """Lowercase, remove punctuation and NLTK stop words, lemmatize with part of speech (as in notebook 01)."""
    p = _nltk()
    text = text.replace("\\n", " ").replace("’", "'")
    text = _CONTRACTION_SPLIT.sub(r"\1", text).lower()
    out = []
    for tok, tag in p["pos_tag"](_TOKEN_RE.findall(text)):
        if tok in p["stop"]:
            continue
        tok = re.sub(r"'s$", "", tok).replace("'", "")
        if not tok or tok in p["stop"]:
            continue
        out.append(p["lemma"].lemmatize(tok, _POS_MAP.get(tag[0], "n")))
    return " ".join(out)


# ---------------------------------------------------------------- recurrent models (notebook 02c, v3)
_RAW_TOKEN_RE = re.compile(r"\n|\w+|[^\w\s]")

def recurrent_tokenize(text, version):
    if version == "prep":
        return text.split()
    return ["<nl>" if t == "\n" else t for t in _RAW_TOKEN_RE.findall(text)]

class RecurrentClassifier(nn.Module):
    """Embedding → dropout → bidirectional RNN/LSTM → mean + max pooling → 4H→64→1 head (notebook 02c)."""
    def __init__(self, cell, vocab_size, embed_dim=128, hidden=128, dropout=0.3, embed_dropout=0.25):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embed_dropout = nn.Dropout(embed_dropout)
        rnn_class = nn.LSTM if cell == "lstm" else nn.RNN
        self.rnn = rnn_class(embed_dim, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * hidden, 64), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, ids, lengths):
        x = self.embed_dropout(self.embedding(ids))
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=ids.size(1))
        mask = (torch.arange(ids.size(1), device=ids.device)[None, :] < lengths.to(ids.device)[:, None]).unsqueeze(-1)
        mean = (out * mask).sum(dim=1) / lengths.to(ids.device)[:, None].float()
        maxp = out.masked_fill(~mask, float("-inf")).max(dim=1).values
        return self.head(torch.cat([mean, maxp], dim=1)).squeeze(-1)


# ---------------------------------------------------------------- transformer models (notebook 03)
class RequiredHead(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        sizes, layers = [768, 512, 256, 128, 64], []
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout)]
        layers.append(nn.Linear(64, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)

class LinearHead(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(768, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)

class TransformerClassifier(nn.Module):
    def __init__(self, encoder, head):
        super().__init__()
        self.encoder, self.head = encoder, head

    def forward(self, input_ids, attention_mask):
        cls = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return self.head(cls.float())


# ---------------------------------------------------------------- the detector
@dataclass
class Detector:
    name: str
    spec: dict
    model: nn.Module
    device: torch.device
    vocab: dict = None
    tokenizer: object = None
    max_len: int = 256

    def _inputs(self, text):
        return preprocess(text) if self.spec["version"] == "prep" else text

    @torch.no_grad()
    def predict_proba(self, texts, batch_size=32):
        """AI probability for each text (list of floats)."""
        single = isinstance(texts, str)
        texts = [texts] if single else list(texts)
        texts = [self._inputs(t) for t in texts]
        probs = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i:i + batch_size]
            if self.spec["kind"] == "recurrent":
                seqs = [[self.vocab.get(tok, 1) for tok in recurrent_tokenize(t, self.spec["version"])][:self.max_len] or [1]
                        for t in chunk]
                lengths = torch.tensor([len(s) for s in seqs])
                ids = torch.zeros(len(seqs), int(lengths.max()), dtype=torch.long)
                for j, s in enumerate(seqs):
                    ids[j, :len(s)] = torch.tensor(s)
                logits = self.model(ids.to(self.device), lengths)
            else:
                chunk = [t if t.strip() else self.tokenizer.unk_token for t in chunk]
                enc = self.tokenizer(chunk, truncation=True, max_length=self.max_len, padding=True, return_tensors="pt")
                logits = self.model(enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device))
            probs += torch.sigmoid(logits.float()).cpu().tolist()
        return probs[0] if single else probs

    def predict(self, text, threshold=THRESHOLD):
        """Predicted class and AI probability for one text."""
        p = float(self.predict_proba(text))
        return dict(model=self.name, label="AI" if p >= threshold else "human", prob_ai=round(p, 6),
                    threshold=threshold, note=NOTE)


DRIVE_CHECKPOINTS = "https://drive.google.com/drive/folders/1E4Anl_B8UvmwV5buXNUr0VJkX7Um6_kG"


def required_files(name):
    """Files (relative to checkpoint_root) that one model needs."""
    spec = MODELS[name]
    files = [f"{spec['run']}/best.pt"]
    if spec["kind"] == "recurrent":
        files.append(f"{os.path.dirname(spec['run'])}/vocab_{spec['version']}.json")
    return files


def check_checkpoints(checkpoint_root):
    """{model name: [missing files]} for every model; an empty list means the model can be loaded."""
    return {n: [f for f in required_files(n) if not os.path.isfile(os.path.join(checkpoint_root, f))] for n in MODELS}


def load_detector(name, checkpoint_root, device=None):
    """Load one of the eight final models with its matching vocabulary (RNN/LSTM) or tokenizer (BERT/RoBERTa)."""
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {list(MODELS)}")
    spec = MODELS[name]
    missing = [f for f in required_files(name) if not os.path.isfile(os.path.join(checkpoint_root, f))]
    if missing:
        raise FileNotFoundError(
            f"Model {name!r} needs {missing} inside {os.path.abspath(checkpoint_root)!r}. Download the folder "
            f"'checkpoints' from Google Drive ({DRIVE_CHECKPOINTS}) and extract it into the repository root, "
            f"or run on Colab, where MyDrive/dl_task2/checkpoints is found automatically.")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run_dir = os.path.join(checkpoint_root, spec["run"])
    ckpt = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)  # own trusted files

    if spec["kind"] == "recurrent":
        cfg = ckpt["config"]
        vocab_path = os.path.join(os.path.dirname(run_dir), f"vocab_{spec['version']}.json")
        with open(vocab_path, encoding="utf-8") as f:
            vocab = json.load(f)
        assert len(vocab) == cfg["vocab_size"], "vocabulary does not match the checkpoint"
        model = RecurrentClassifier(cfg["cell"], cfg["vocab_size"], embed_dim=cfg.get("embed_dim", 128),
                                    hidden=cfg["hidden"], dropout=cfg.get("dropout", 0.3),
                                    embed_dropout=cfg.get("embed_dropout", 0.25))
        model.load_state_dict(ckpt["model_state"])
        return Detector(name, spec, model.to(device).eval(), device, vocab=vocab, max_len=cfg.get("max_len", 256))

    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(spec["hf"])
    encoder = AutoModel.from_pretrained(spec["hf"])
    if spec["kind"] == "frozen":                      # pretrained encoder + trained head
        head = (RequiredHead if ckpt["kind"] == "required" else LinearHead)(ckpt["dropout"])
        head.load_state_dict(ckpt["head_state"])
        model = TransformerClassifier(encoder, head)
    else:                                             # pretrained encoder with fine-tuned top layers + head
        model = TransformerClassifier(encoder, RequiredHead(ckpt["head_dropout"]))
        result = model.load_state_dict(ckpt["trainable_state"], strict=False)
        assert not result.unexpected_keys, result.unexpected_keys
    return Detector(name, spec, model.to(device).eval(), device, tokenizer=tokenizer,
                    max_len=MAX_LEN_TRANSFORMER[spec["version"]])


def predict(text, model="roberta_raw", checkpoint_root="runs/final", threshold=THRESHOLD):
    """One-call helper: load the model (cached) and return {'label', 'prob_ai', ...}."""
    key = (model, checkpoint_root)
    if key not in _CACHE:
        _CACHE[key] = load_detector(model, checkpoint_root)
    return _CACHE[key].predict(text, threshold)

_CACHE = {}
