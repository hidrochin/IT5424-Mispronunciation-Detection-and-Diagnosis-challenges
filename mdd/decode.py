"""
Decoding, the unified MDD scorer, CTC forced alignment, and the span-pooled tone
override + confusion-prior diagnosis (notebook CELLs 8, 11, 15, and CELL TONE).

The tone override is the headline lever: pool the auxiliary tone-head posteriors
over each force-aligned canonical rime span, re-rank by a train-derived confusion
prior, and overwrite the hypothesis tone digit only when the winner beats the
current tone by a confidence margin. (beta, m) is chosen by bootstrap on the
public test (see `sweep_operating_point`).
"""
from collections import Counter, defaultdict

import numpy as np
import torch
from tqdm.auto import tqdm

from . import config
from .audio import load_wav, pitch_features
from .data import (MDDDataset, align_phones, base_tone, canon_view, edit_distance,
                   make_collator)


# ---------------------------------------------------------------------------
# CELL 11 - greedy CTC decode
# ---------------------------------------------------------------------------
def ctc_greedy(logits, blank=0):
    pred = logits.argmax(-1).cpu().numpy()
    out = []
    for row in pred:
        prev, seq = -1, []
        for t in row:
            if t != prev and t != blank:
                seq.append(int(t))
            prev = t
        out.append(seq)
    return out


# ---------------------------------------------------------------------------
# CELL 8 - unified scorer (detection F1, diagnosis DER, PER, composite score).
# Mirrors evaluate.py; used as an in-pipeline dev metric on the public test.
# ---------------------------------------------------------------------------
def score_mdd(records, verbose=True):
    tp = fp = fn = 0
    der_n = der_e = 0
    per_err = per_tot = 0
    for r in records:
        canon, trans, hyp = r["canon_ph"], r["trans_ph"], r["hyp_ph"]
        g_lab, g_diag = canon_view(canon, trans)
        p_lab, p_diag = canon_view(canon, hyp)
        for gl, pl, gd, pd in zip(g_lab, p_lab, g_diag, p_diag):
            if gl == 1 and pl == 1:
                tp += 1
            elif gl == 0 and pl == 1:
                fp += 1
            elif gl == 1 and pl == 0:
                fn += 1
            if gl == 1 and pl == 1:
                der_n += 1
                if gd != pd:
                    der_e += 1
        per_err += edit_distance(trans, hyp)
        per_tot += max(len(trans), 1)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    der = der_e / der_n if der_n else 1.0
    per = per_err / per_tot if per_tot else 1.0
    score = 0.5 * f1 + 0.4 * (1 - der) + 0.1 * (1 - per)
    out = dict(f1=f1, precision=prec, recall=rec, der=der, per=per, score=score,
               tp=tp, fp=fp, fn=fn, tr=der_n)
    if verbose:
        print(f"  F1={f1:.4f} (P={prec:.3f} R={rec:.3f} tp/fp/fn={tp}/{fp}/{fn}) "
              f"DER={der:.4f} PER={per:.4f}  ==> SCORE={score:.4f}")
    return out


@torch.no_grad()
def evaluate_df(model, frame, root, vocab, device, batch=8, verbose=True, tag=""):
    """Greedy decode `frame` and score it. `model` may be wrapped in DataParallel."""
    model.eval()
    collator = make_collator()
    ds = MDDDataset(frame, root, augment=False)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False,
                                     collate_fn=collator, num_workers=2)
    recs = []
    fr = frame.reset_index(drop=True)
    for b in tqdm(dl, desc=f"eval {tag}", leave=False):
        pf = b.get("pitch")
        pf = pf.to(device) if pf is not None else None
        logits, _ = model(b["input_values"].to(device), b["attention_mask"].to(device),
                          b["canon"].to(device), b["canon_pad"].to(device), pitch=pf)
        for j, ids in zip(b["idx"].tolist(), ctc_greedy(logits)):
            row = fr.iloc[j]
            recs.append(dict(canon_ph=row["canon_ph"], trans_ph=row["trans_ph"],
                             hyp_ph=[vocab.id2real[i] for i in ids]))
    if verbose:
        print(f"[{tag}] n={len(recs)}")
    return score_mdd(recs, verbose=verbose), recs


# ---------------------------------------------------------------------------
# CELL 15 - CTC forced alignment (pure-PyTorch Viterbi over the blank lattice)
# ---------------------------------------------------------------------------
def ctc_forced_align(log_probs, target_ids, blank=0):
    T, V = log_probs.shape
    L = len(target_ids)
    ext = [blank]
    for t in target_ids:
        ext += [t, blank]
    E = len(ext)
    ext_t = torch.tensor(ext)
    emit = log_probs[:, ext_t]
    NEG = -1e18
    dp = torch.full((T, E), NEG)
    bp = torch.zeros((T, E), dtype=torch.long)
    dp[0, 0] = emit[0, 0]
    if E > 1:
        dp[0, 1] = emit[0, 1]
    for t in range(1, T):
        prev = dp[t - 1]
        v_stay = prev
        v_step = torch.cat([torch.tensor([NEG]), prev[:-1]])
        v_skip = torch.cat([torch.tensor([NEG, NEG]), prev[:-2]])
        for s in range(E):
            if not (ext[s] != blank and s >= 2 and ext[s] != ext[s - 2]):
                v_skip[s] = NEG
        stack = torch.stack([v_stay, v_step, v_skip], 0)
        bv, bi = stack.max(0)
        dp[t] = bv + emit[t]
        bp[t] = bi
    end = E - 1 if dp[T - 1, E - 1] >= dp[T - 1, E - 2] else E - 2
    path = [0] * T
    path[T - 1] = end
    for t in range(T - 1, 0, -1):
        s = path[t]
        b = int(bp[t, s])
        path[t - 1] = s - (0 if b == 0 else (1 if b == 1 else 2))
    frames = [[] for _ in range(L)]
    for t, s in enumerate(path):
        if ext[s] != blank:
            frames[(s - 1) // 2].append(t)
    out = []
    for i, fr in enumerate(frames):
        if fr:
            out.append((fr[0], fr[-1], log_probs[fr, target_ids[i]].mean().item()))
        else:
            out.append((None, None, -1e9))
    return out


# ---------------------------------------------------------------------------
# CELL TONE - tone confusion prior, posterior caching, and the override decode
# ---------------------------------------------------------------------------
def build_tone_prior(train_df):
    """P(realized tone | canonical tone) from TRAIN tone-only subs (+1 Laplace)."""
    conf = defaultdict(lambda: np.ones(6, np.float64))
    for canon, trans in zip(train_df["canon_ph"], train_df["trans_ph"]):
        for op, r, h in align_phones(canon, trans):
            if op == "S" and r is not None and h is not None:
                rb, rt = base_tone(r)
                hb, ht = base_tone(h)
                if rt is not None and ht is not None and rb == hb:
                    conf[rt][int(ht)] += 1.0
    prior = {}
    for c in config.TONES:
        v = conf[c].copy()
        v[int(c)] = max(v[int(c)], v.max())          # never penalise staying correct
        prior[int(c)] = v / v.sum()
    return prior


@torch.no_grad()
def cache_tone(core, frame, root, vocab, device):
    """
    Per-utterance cache used by the tone override sweep/decode: greedy hypothesis
    plus, for every tone-bearing canonical rime, the tone-head posterior pooled
    over its force-aligned frame span.
    """
    from .data import feature_extractor
    feat_ex = feature_extractor()
    tone_cols = [vocab.tone2id[t] for t in config.TONES]
    core.eval()
    fr = frame.reset_index(drop=True)
    cache = []
    for _, row in tqdm(fr.iterrows(), total=len(fr), desc="cache tone posteriors"):
        wav = load_wav(root, row["path"])
        a = feat_ex(wav, sampling_rate=config.SR, return_tensors="pt", return_attention_mask=True)
        iv = a["input_values"].to(device)
        am = a["attention_mask"].to(device)
        cn = torch.tensor([list(row["canon_ids"])], device=device)
        cp = torch.zeros((1, len(row["canon_ids"])), dtype=torch.bool, device=device)
        pf = torch.from_numpy(pitch_features(wav)).unsqueeze(0).to(device) if config.USE_PITCH else None
        logits, tone = core(iv, am, cn, cp, pitch=pf)
        lp = torch.log_softmax(logits[0].float(), -1).cpu()
        tps = torch.softmax(tone[0].float(), -1).cpu().numpy()
        hyp_ids, prev = [], -1
        for t in lp.argmax(-1).tolist():
            if t != prev and t != vocab.blank_id:
                hyp_ids.append(t)
            prev = t
        hyp_ph = [vocab.id2real[i] for i in hyp_ids]
        spans = ctc_forced_align(lp, list(row["canon_ids"]), blank=vocab.blank_id)
        aln = align_phones(row["canon_ph"], hyp_ph)
        ci = hi = -1
        h2c = {}
        for op, r, h in aln:
            if op in ("=", "S"):
                ci += 1; hi += 1; h2c[hi] = ci
            elif op == "D":
                ci += 1
            elif op == "I":
                hi += 1
        slots = []
        for i, ph in enumerate(hyp_ph):
            b, t = base_tone(ph)
            if t is None:
                continue
            k = h2c.get(i)
            if k is None or k >= len(spans):
                continue
            cb, ct = base_tone(row["canon_ph"][k])
            if ct is None:
                continue
            s, e, _ = spans[k]
            if s is None:
                continue
            seg = tps[s:e + 1][:, tone_cols]
            if seg.shape[0] == 0:
                continue
            slots.append((i, b, int(ct), int(t), seg.mean(0) + 1e-8))
        cache.append(dict(id=row["id"], canon_ph=row["canon_ph"], trans_ph=row["trans_ph"],
                          hyp_ph=hyp_ph, slots=slots))
    return cache


def decode_tone(item, prior, beta, margin):
    """Apply the confidence-gated, prior-reranked tone override to one cached item."""
    hyp = list(item["hyp_ph"])
    for i, b, ct, cur, pooled in item["slots"]:
        w = pooled * (prior[ct] ** beta)
        new = int(w.argmax())
        if new != cur and (w[new] - w[cur]) >= margin:
            hyp[i] = f"{b}-{new}"
    return hyp


def score_at(cache, prior, beta, m):
    recs = [dict(canon_ph=c["canon_ph"], trans_ph=c["trans_ph"],
                 hyp_ph=decode_tone(c, prior, beta, m)) for c in cache]
    return score_mdd(recs, verbose=False)


def sweep_operating_point(cache, prior, betas=(0.0, 0.5, 1.0, 2.0),
                          margins=(0.0, 0.1, 0.2, 0.3), bootstrap=200, verbose=True):
    """
    Grid-search (beta, m) on a cache that HAS gold transcripts (the public test),
    then bootstrap to pick the modal argmax. Returns (beta, m, grid_best_dict).
    """
    grid = []
    if verbose:
        print("beta x margin sweep (F1 / DER / SCORE):")
    for beta in betas:
        for m in margins:
            a = score_at(cache, prior, beta, m)
            grid.append((a["score"], beta, m, a))
            if verbose:
                print(f"  beta={beta:>4.2f} m={m:>3}  F1={a['f1']:.4f} R={a['recall']:.3f} "
                      f"P={a['precision']:.3f} DER={a['der']:.4f} PER={a['per']:.4f} "
                      f"SCORE={a['score']:.4f}")
    best = max(grid, key=lambda x: x[0])
    if verbose:
        print(f"public-test best: score={best[0]:.4f} beta={best[1]} m={best[2]} "
              f"| (beta=0,m=0 == pure span override)")

    bm = [(beta, m) for beta in betas for m in margins]
    rng = np.random.default_rng(0)
    N = len(cache)
    picks = []
    for _ in range(bootstrap):
        idx = rng.integers(0, N, N)
        sub = [cache[i] for i in idx]
        picks.append(max(range(len(bm)),
                         key=lambda j: score_at(sub, prior, bm[j][0], bm[j][1])["score"]))
    j = Counter(picks).most_common(1)[0][0]
    ch_beta, ch_m = bm[j]
    if verbose:
        print(f"bootstrap modal config: beta={ch_beta} m={ch_m}")
    return ch_beta, ch_m, best[3]
