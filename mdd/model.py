"""
LingWav2Vec2-style model + Focal/plain CTC losses (notebook CELL 10).

wav2vec2 backbone -> gated 7-dim pitch fusion -> linguistic cross-attention
(query = acoustic, key/value = canonical phoneme embeddings) -> dual CTC heads:
a main head over the anti-phone vocab and an auxiliary 6-way tone head.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class SwiGLU(nn.Module):
    def __init__(self, d, h, p=0.1):
        super().__init__()
        self.w1 = nn.Linear(d, h)
        self.w2 = nn.Linear(d, h)
        self.w3 = nn.Linear(h, d)
        self.drop = nn.Dropout(p)

    def forward(self, x):
        return self.w3(self.drop(F.silu(self.w1(x)) * self.w2(x)))


class PosEnc(nn.Module):
    def __init__(self, d, mx=256):
        super().__init__()
        pe = torch.zeros(mx, d)
        pos = torch.arange(mx).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class LinguisticEncoder(nn.Module):
    def __init__(self, d, vocab, heads=8, ffn=1536, p=0.1):
        super().__init__()
        self.emb = nn.Embedding(vocab, d, padding_idx=0)
        self.pos = PosEnc(d)
        self.qn = RMSNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.ffn_norm = RMSNorm(d)
        self.ffn = SwiGLU(d, ffn, p)
        self.out_norm = RMSNorm(d)

    def forward(self, acoustic, canon_ids, canon_pad):
        ling = self.pos(self.emb(canon_ids))
        att, _ = self.attn(self.qn(acoustic), ling, ling, key_padding_mask=canon_pad)
        x = acoustic + att
        x = x + self.ffn(self.ffn_norm(x))
        return self.out_norm(x)


class LingWav2Vec2MDD(nn.Module):
    def __init__(self, base, vocab, n_tone, use_tone=True, use_pitch=True, pitch_dim=2):
        super().__init__()
        from transformers import Wav2Vec2Model
        self.w2v2 = Wav2Vec2Model.from_pretrained(base)
        self.w2v2.config.mask_time_prob = 0.05      # SpecAugment (active in train mode)
        self.w2v2.config.mask_feature_prob = 0.01
        self.w2v2.config.mask_time_length = 10
        self.w2v2.config.mask_feature_length = 16
        d = self.w2v2.config.hidden_size
        self.use_pitch = use_pitch
        if use_pitch:
            self.pitch_proj = nn.Sequential(nn.Linear(pitch_dim, d), nn.GELU(), nn.Linear(d, d))
            self.pitch_gate = nn.Parameter(torch.zeros(1))   # start at 0 -> no disruption
        self.ling = LinguisticEncoder(d, vocab)
        self.drop = nn.Dropout(0.1)
        self.lm_head = nn.Linear(d, vocab)
        self.use_tone = use_tone
        if use_tone:
            self.tone_head = nn.Linear(d, n_tone)

    def freeze_feature_encoder(self):
        self.w2v2.feature_extractor._freeze_parameters()

    def feat_lengths(self, attn_mask):
        return self.w2v2._get_feat_extract_output_lengths(attn_mask.sum(-1)).long()

    def forward(self, input_values, attention_mask, canon, canon_pad, pitch=None):
        h = self.w2v2(input_values, attention_mask=attention_mask).last_hidden_state
        if self.use_pitch and pitch is not None:
            p = pitch.transpose(1, 2)
            p = F.interpolate(p, size=h.size(1), mode="linear", align_corners=False)
            p = self.pitch_proj(p.transpose(1, 2))
            h = h + torch.tanh(self.pitch_gate) * p           # gated fusion
        h = self.ling(h, canon, canon_pad)
        h = self.drop(h)
        logits = self.lm_head(h)
        tone = self.tone_head(h) if self.use_tone else None
        return logits, tone


def focal_ctc(logits, targets, in_len, tgt_len, blank=0, alpha=0.99, gamma=2.0):
    lp = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
    ctc = F.ctc_loss(lp, targets, in_len, tgt_len, blank=blank,
                     reduction="none", zero_infinity=True)
    p = torch.exp(-(ctc / tgt_len.clamp(min=1).float()))
    return (alpha * (1 - p) ** gamma * ctc).mean()


def plain_ctc(logits, targets, in_len, tgt_len, blank=0):
    lp = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
    return F.ctc_loss(lp, targets, in_len, tgt_len, blank=blank,
                      reduction="mean", zero_infinity=True)


def build_model(vocab, use_pitch=True, pitch_dim=2, use_tone=True, device="cpu"):
    """Construct LingWav2Vec2MDD sized to `vocab` and move it to `device`."""
    from . import config
    core = LingWav2Vec2MDD(config.BASE_MODEL, vocab.vocab_size, vocab.n_tone,
                           use_tone=use_tone, use_pitch=use_pitch, pitch_dim=pitch_dim)
    return core.to(device)


def load_checkpoint(core, ckpt_path, device="cpu"):
    """Load unwrapped state-dict weights (saved by the trainer) into `core`."""
    state = torch.load(ckpt_path, map_location=device)
    core.load_state_dict(state)
    return core
