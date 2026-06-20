"""
Data layer: metadata loading, phoneme tokenisation, the anti-phone vocabulary,
Levenshtein alignment, the torch Dataset and the padding collator.

This is the verbatim logic of notebook CELLs 3-9, repackaged so the vocabulary
is an explicit object (`Vocab`) passed around instead of a notebook global.
"""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config
from .audio import load_wav, pitch_features


# ---------------------------------------------------------------------------
# CELL 4 - tokenisation
# ---------------------------------------------------------------------------
def tokenize_phones(s):
    if not isinstance(s, str):
        return []
    return [t for t in s.replace("$", " ").split() if t]


def base_tone(tok):
    """Split a phone token into (base, tone_digit_or_None). e.g. 'iə-4' -> ('iə','4')."""
    if "-" in tok:
        b, t = tok.rsplit("-", 1)
        if t and t[0].isdigit():
            return b, t
    return tok, None


# ---------------------------------------------------------------------------
# CELL 3 - load a split (text + phones) into one frame
# ---------------------------------------------------------------------------
def load_split(meta_dir, text_names, phone_names):
    meta_dir = Path(meta_dir)
    text_file = next(f for f in text_names if (meta_dir / f).exists())
    phone_file = next(f for f in phone_names if (meta_dir / f).exists())
    text = pd.read_csv(meta_dir / text_file)
    phones = pd.read_csv(meta_dir / phone_file)
    assert (text["id"].values == phones["id"].values).all(), "id ordering mismatch"
    return pd.DataFrame({
        "id": text["id"],
        "path": text["path"],
        "canonical_text": text["canonical"],
        "transcript_text": text["transcript"],
        "canonical": phones["canonical"],
        "transcript": phones["transcript"],
    })


def load_train(train_root):
    meta = Path(train_root) / "metadata"
    return load_split(meta, ["train.csv"], ["train_phones.csv"])


def load_public(public_root):
    meta = Path(public_root) / "metadata"
    return load_split(meta, ["public_test.csv"], ["public_test_phones.csv"])


def load_lexicon(train_root):
    lex = {}
    with open(Path(train_root) / "metadata" / "lexicon_vmd.txt", encoding="utf-8") as f:
        for line in f:
            toks = line.rstrip("\n").split(maxsplit=1)
            if len(toks) == 2:
                lex[toks[0]] = toks[1].strip()
    return lex


# ---------------------------------------------------------------------------
# CELL 5 - the anti-phone vocabulary (and tone vocabulary)
# ---------------------------------------------------------------------------
class Vocab:
    """
    Main CTC vocab: 0 = pad/blank, 1..N_REAL-1 = real phones, then an anti-phone
    '!p' (id = real id + ANTI_OFFSET) for every phone. Anti-phones are a TRAINING
    device; ID2REAL maps both real and anti ids back to the real phone string at
    decode time so the grader never sees an anti-token.

    Tone CTC vocab (auxiliary): 0=blank, 1=<none>, 2..7 = tones 0..5.
    """

    def __init__(self, phone_vocab):
        self.phone_vocab = list(phone_vocab)
        self.phone2id = {"<pad>": 0}
        for i, ph in enumerate(self.phone_vocab):
            self.phone2id[ph] = i + 1
        self.n_real = len(self.phone2id)
        self.anti_offset = self.n_real
        for ph in self.phone_vocab:
            self.phone2id["!" + ph] = self.phone2id[ph] + self.anti_offset
        self.id2phone = {i: p for p, i in self.phone2id.items()}
        self.id2real = {i: (p[1:] if i >= self.anti_offset else p)
                        for p, i in self.phone2id.items()}
        self.vocab_size = len(self.phone2id)
        self.blank_id = 0

        self.tone2id = {"<blank>": 0, "<none>": 1}
        for t in config.TONES:
            self.tone2id[t] = len(self.tone2id)
        self.n_tone = len(self.tone2id)

    # -- builders --
    @classmethod
    def build(cls, frames):
        """Build the vocab from the union of canon + trans phones across `frames`."""
        phones = set()
        for d in frames:
            for seq in d["canon_ph"]:
                phones.update(seq)
            for seq in d["trans_ph"]:
                phones.update(seq)
        return cls(sorted(phones))

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.phone2id, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            phone2id = json.load(f)
        # reconstruct the ordered real-phone list (ids 1..n_real-1, no anti, no pad)
        reals = sorted((i, p) for p, i in phone2id.items()
                       if p != "<pad>" and not p.startswith("!"))
        return cls([p for _, p in reals])

    # -- encoders --
    def is_anti(self, i):
        return i >= self.anti_offset

    def enc_phones(self, seq):
        return [self.phone2id[p] for p in seq]

    def enc_phones_safe(self, seq):
        """Like enc_phones but maps OOV phones to blank (used for unseen private canon)."""
        return [self.phone2id.get(p, self.blank_id) for p in seq]

    def enc_tones(self, seq):
        out = []
        for p in seq:
            _, t = base_tone(p)
            out.append(self.tone2id["<none>"] if t is None else self.tone2id[t])
        return out


# ---------------------------------------------------------------------------
# CELL 7 - alignment + gold-label derivation
# ---------------------------------------------------------------------------
def align_phones(ref, hyp):
    R, H = len(ref), len(hyp)
    dp = [[0] * (H + 1) for _ in range(R + 1)]
    bt = [[None] * (H + 1) for _ in range(R + 1)]
    for i in range(1, R + 1):
        dp[i][0] = i; bt[i][0] = "D"
    for j in range(1, H + 1):
        dp[0][j] = j; bt[0][j] = "I"
    for i in range(1, R + 1):
        for j in range(1, H + 1):
            same = ref[i - 1] == hyp[j - 1]
            ch = ((dp[i - 1][j - 1] + (0 if same else 1), "=" if same else "S"),
                  (dp[i - 1][j] + 1, "D"),
                  (dp[i][j - 1] + 1, "I"))
            dp[i][j], bt[i][j] = min(ch, key=lambda x: x[0])
    i, j, out = R, H, []
    while i > 0 or j > 0:
        op = bt[i][j]
        if op in ("=", "S"):
            out.append((op, ref[i - 1], hyp[j - 1])); i -= 1; j -= 1
        elif op == "D":
            out.append(("D", ref[i - 1], None)); i -= 1
        else:
            out.append(("I", None, hyp[j - 1])); j -= 1
    return out[::-1]


def canon_view(canon, other):
    """Project an alignment onto canonical positions -> (labels, diagnoses)."""
    L = len(canon)
    aln = align_phones(canon, other)
    cur = [(0, canon[k]) for k in range(L)]
    pos = -1
    for op, r, h in aln:
        if op == "I":
            continue
        pos += 1
        if pos >= L:
            break
        if op == "=":
            cur[pos] = (0, r)
        elif op == "S":
            cur[pos] = (1, h)
        elif op == "D":
            cur[pos] = (1, "<DEL>")
    return [c[0] for c in cur], [c[1] for c in cur]


def edit_distance(a, b):
    return sum(1 for op, *_ in align_phones(a, b) if op != "=")


def build_anti_target(vocab, canon_ph, trans_ph):
    """CTC target = realized transcript, substituted phones emitted as anti-phones."""
    out = []
    for op, r, h in align_phones(canon_ph, trans_ph):
        if op == "D":
            continue
        pid = vocab.phone2id[h]
        out.append(pid + vocab.anti_offset if op == "S" else pid)
    return out


# ---------------------------------------------------------------------------
# Frame preparation: add the tokenised / encoded columns the dataset expects.
# ---------------------------------------------------------------------------
def add_phone_cols(df):
    df = df.copy()
    df["canon_ph"] = df["canonical"].apply(tokenize_phones)
    df["trans_ph"] = df["transcript"].apply(tokenize_phones)
    return df


def encode_frame(df, vocab, has_transcript=True, safe_canon=False):
    """
    Attach the id columns the Dataset reads. With has_transcript=False (private
    test) the transcript columns are filled with the canonical as a harmless
    placeholder — decode/score never read them on a label-free split.
    """
    df = df.copy()
    enc = vocab.enc_phones_safe if safe_canon else vocab.enc_phones
    df["canon_ids"] = df["canon_ph"].apply(enc)
    if has_transcript:
        df["trans_ids"] = df["trans_ph"].apply(vocab.enc_phones)
        df["tone_ids"] = df["trans_ph"].apply(vocab.enc_tones)
        df["trans_anti_ids"] = [build_anti_target(vocab, c, t)
                                for c, t in zip(df["canon_ph"], df["trans_ph"])]
    else:
        df["trans_ph"] = df["canon_ph"]
        df["trans_ids"] = df["canon_ids"]
        df["tone_ids"] = df["canon_ph"].apply(vocab.enc_tones)
        df["trans_anti_ids"] = df["canon_ids"]
    return df


def add_speaker_col(df):
    spk_re = re.compile(r"^(?P<spk>.+)_(?P<utt>\d+)$")
    df = df.copy()
    df["speaker"] = df["id"].apply(
        lambda uid: (spk_re.match(uid).group("spk") if spk_re.match(uid) else uid))
    return df


# ---------------------------------------------------------------------------
# CELL 9 - Dataset + collator
# ---------------------------------------------------------------------------
class MDDDataset(torch.utils.data.Dataset):
    def __init__(self, frame, root, max_sec=14.0, augment=False):
        self.r = frame.reset_index(drop=True)
        self.root = root
        self.max_n = int(max_sec * config.SR)
        self.augment = augment

    def __len__(self):
        return len(self.r)

    def _aug(self, wav):
        if np.random.rand() < 0.5:                      # additive noise 15-35 dB SNR
            snr = np.random.uniform(15, 35)
            sp = (wav ** 2).mean() + 1e-10
            wav = wav + np.random.randn(*wav.shape).astype(np.float32) * np.sqrt(sp / (10 ** (snr / 10)))
        if np.random.rand() < 0.5:                      # gain +-6 dB
            wav = wav * (10 ** (np.random.uniform(-6, 6) / 20))
        if np.random.rand() < 0.3:                      # time shift +-100 ms
            s = int(np.random.uniform(-0.1, 0.1) * config.SR)
            if s > 0:
                wav = np.concatenate([np.zeros(s, np.float32), wav[:-s]])
            elif s < 0:
                wav = np.concatenate([wav[-s:], np.zeros(-s, np.float32)])
        return wav.astype(np.float32)

    def __getitem__(self, i):
        row = self.r.iloc[i]
        wav = load_wav(self.root, row["path"])
        if self.augment:
            wav = self._aug(wav)
        if len(wav) > self.max_n:
            wav = wav[:self.max_n]
        pitch = pitch_features(wav) if config.USE_PITCH else None  # AFTER augmentation
        return dict(idx=i, input_values=wav, pitch=pitch,
                    labels=row["trans_anti_ids"], tones=row["tone_ids"],
                    canon=row["canon_ids"])


class Collator:
    def __init__(self, feat_ex):
        self.fe = feat_ex

    def __call__(self, batch):
        a = self.fe([b["input_values"] for b in batch], sampling_rate=config.SR,
                    padding=True, return_tensors="pt", return_attention_mask=True)

        def pad2d(seqs, val=0):
            m = max(len(s) for s in seqs)
            t = torch.full((len(seqs), m), val, dtype=torch.long)
            ln = torch.tensor([len(s) for s in seqs], dtype=torch.long)
            for i, s in enumerate(seqs):
                t[i, :len(s)] = torch.tensor(s, dtype=torch.long)
            return t, ln

        labels, label_len = pad2d([b["labels"] for b in batch])
        tones, tone_len = pad2d([b["tones"] for b in batch])
        canon, canon_len = pad2d([b["canon"] for b in batch])
        canon_pad = torch.arange(canon.size(1))[None, :] >= canon_len[:, None]
        out = dict(input_values=a["input_values"], attention_mask=a["attention_mask"],
                   labels=labels, label_len=label_len, tones=tones, tone_len=tone_len,
                   canon=canon, canon_pad=canon_pad,
                   idx=torch.tensor([b["idx"] for b in batch]))
        if batch[0]["pitch"] is not None:
            fp = max(p["pitch"].shape[0] for p in batch)
            C = batch[0]["pitch"].shape[1]
            pt = torch.zeros(len(batch), fp, C, dtype=torch.float32)
            for i, p in enumerate(batch):
                arr = torch.from_numpy(p["pitch"])
                pt[i, :arr.shape[0]] = arr
            out["pitch"] = pt
        return out


_FEAT_EX = None


def feature_extractor():
    """Lazily load the shared Wav2Vec2FeatureExtractor (matches the notebook)."""
    global _FEAT_EX
    if _FEAT_EX is None:
        from transformers import Wav2Vec2FeatureExtractor
        _FEAT_EX = Wav2Vec2FeatureExtractor.from_pretrained(config.BASE_MODEL)
    return _FEAT_EX


def make_collator():
    return Collator(feature_extractor())
