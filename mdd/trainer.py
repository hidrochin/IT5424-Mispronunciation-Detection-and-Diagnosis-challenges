"""
Training loop (notebook CELLs 12-13, exp_tone variant).

Trains on the FULL labelled train set (no held-out fold, to keep every scarce
error example), validates each epoch on the labelled public test, and saves the
checkpoint with the best public-test competition score. Multi-GPU via
DataParallel; differential LR so the fresh heads learn fast while the pretrained
wav2vec2 backbone adapts slowly.
"""
import math

import torch
import torch.nn as nn
from tqdm.auto import tqdm

from . import config
from .data import MDDDataset, make_collator
from .decode import evaluate_df
from .model import build_model, focal_ctc, plain_ctc


def make_parallel(m):
    if torch.cuda.device_count() > 1:
        return nn.DataParallel(m)
    return m


def train_exp_tone(train_df, val_df, train_root, val_root, vocab, device,
                   checkpoint_path, epochs=40, bs=16, accum=1, lr=3e-5,
                   head_lr=5e-4, warmup=0.05, tone_w=0.3, focal_gamma=2.0,
                   freeze_cnn=True, warmup_plain=1, init_from=None):
    """
    Fine-tune the exp_tone model. Saves the best (by public-test score) unwrapped
    state-dict to `checkpoint_path`. Returns (core, best_dict).
    """
    # Mixed precision only on CUDA; on CPU fall back to a no-op so the smoke test
    # (`--device cpu`) still runs end to end.
    use_amp = str(device).startswith("cuda")
    if use_amp:
        try:
            from torch.amp import autocast, GradScaler
            _amp = lambda: autocast("cuda")
            scaler = GradScaler("cuda")
        except Exception:  # older torch
            from torch.cuda.amp import autocast, GradScaler
            _amp = autocast
            scaler = GradScaler()
    else:
        from contextlib import nullcontext

        class _NoScaler:
            def scale(self, x): return x
            def unscale_(self, opt): pass
            def step(self, opt): opt.step()
            def update(self): pass

        _amp = nullcontext
        scaler = _NoScaler()

    collator = make_collator()
    tr = train_df.reset_index(drop=True)
    ngpu = max(1, torch.cuda.device_count())
    ds = MDDDataset(tr, train_root, augment=True)
    print(f"train_exp_tone: train={len(tr)} | val(public-test)={len(val_df)} | "
          f"GPUs={ngpu} | per-step batch={bs} (={bs // ngpu}/GPU) x accum {accum}")
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True,
                                     collate_fn=collator, num_workers=4, pin_memory=True)

    core = build_model(vocab, use_pitch=config.USE_PITCH, pitch_dim=config.PITCH_DIM,
                       use_tone=tone_w > 0, device=device)
    if init_from is not None:
        core.load_state_dict(torch.load(init_from, map_location=device))
        print("warm-start:", init_from)
    if freeze_cnn:
        core.freeze_feature_encoder()
    model = make_parallel(core)

    new_keys = ("ling", "lm_head", "tone_head", "pitch_proj", "pitch_gate")
    head_p, base_p = [], []
    for n, p in core.named_parameters():
        if not p.requires_grad:
            continue
        (head_p if any(k in n for k in new_keys) else base_p).append(p)
    print(f"param groups: head={sum(p.numel() for p in head_p) / 1e6:.1f}M @ {head_lr:.0e} | "
          f"backbone={sum(p.numel() for p in base_p) / 1e6:.1f}M @ {lr:.0e}")
    opt = torch.optim.AdamW([{"params": base_p, "lr": lr},
                             {"params": head_p, "lr": head_lr}], weight_decay=0.005)
    total = (len(dl) // accum) * epochs
    wu = int(warmup * total)

    def lr_lambda(s):
        if s < wu:
            return s / max(1, wu)
        prog = (s - wu) / max(1, total - wu)
        return 0.5 * (1 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best = {"score": -1}
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        running = 0.0
        for st, b in enumerate(tqdm(dl, desc=f"ep{ep}", leave=False)):
            iv = b["input_values"].to(device)
            am = b["attention_mask"].to(device)
            cn = b["canon"].to(device)
            cp = b["canon_pad"].to(device)
            pf = b.get("pitch")
            pf = pf.to(device) if pf is not None else None
            in_len = core.feat_lengths(am).to(device)
            with _amp():
                logits, tone = model(iv, am, cn, cp, pitch=pf)
            if ep < warmup_plain:
                loss = plain_ctc(logits, b["labels"].to(device), in_len, b["label_len"].to(device))
            else:
                loss = focal_ctc(logits, b["labels"].to(device), in_len,
                                 b["label_len"].to(device), gamma=focal_gamma)
            if tone is not None:
                loss = loss + tone_w * plain_ctc(tone, b["tones"].to(device), in_len,
                                                 b["tone_len"].to(device))
            scaler.scale(loss / accum).backward()
            running += loss.item()
            if (st + 1) % accum == 0:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(core.parameters(), 5.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sched.step()
        agg, _ = evaluate_df(model, val_df, val_root, vocab, device, batch=2 * bs,
                             tag=f"public ep{ep}")
        print(f"ep{ep} loss={running / len(dl):.3f} lr={sched.get_last_lr()[0]:.2e} "
              f"public_score={agg['score']:.4f} (P={agg['precision']:.3f} R={agg['recall']:.3f})")
        if agg["score"] > best["score"]:
            best = {"score": agg["score"], "ep": ep}
            torch.save(core.state_dict(), checkpoint_path)
            print(f"  * saved best (score={agg['score']:.4f}) -> {checkpoint_path}")
    print("best:", best)
    return core, best
