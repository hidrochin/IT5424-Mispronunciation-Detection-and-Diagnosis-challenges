# EXPERIMENT TONE - the consolidated tone subsystem (merges old E1 + E4 + E5).
# Generates exp_tone.ipynb (independent, Kaggle-runnable).
#
# 72% of test substitutions are tone-only and tone lives in F0 / voice quality,
# which SSL speech models capture weakly -> this is the highest-leverage DOMAIN
# lever. It attacks BOTH detection F1 (catch tone errors) and DER (name the right
# tone; weight 0.4, currently a ~0.40 coin-flip). Three changes vs the main
# pipeline, all on the tone axis:
#   (a) FEATURES (train-time): replace [logF0, dlogF0] with a richer prosody +
#       voice-quality contour (PITCH_DIM=7):
#         - speaker-RELATIVE register: voiced-only z-normalized logF0   (old E4)
#         - register-FREE tone shape: register minus a ~150 ms moving average (E4)
#         - delta of the register
#         - log-energy, voicing, a zero-crossing CREAK proxy, an autocorr HNR proxy
#           -> ngã/sắc (both rising) and nặng/huyền (both low) differ by
#              GLOTTALIZATION, not F0, so voice quality is needed to tell them apart (E1)
#   (b) SPAN-LEVEL tone override (decode): force-align canonical, pool the tone-head
#       posteriors over each tone-bearing canonical span, decide tone over the whole
#       rime instead of per CTC frame (old E1).
#   (c) TONE-CONFUSION DIAGNOSIS PRIOR (decode): re-rank the pooled tone posteriors by
#       posterior * P(realized|canonical)**beta, the prior built from TRAIN tone-only
#       substitutions (old E5). beta=0 == pure span override.
# Both decode edits are CONFIDENCE-GATED by a margin m (only flip a tone when the
# winner beats the hypothesis's current tone by m) so they don't flip already-correct
# tones on clean children's-sentence speech (the FP flood the E2 analysis exposed).
# m=0,beta=0 reproduces the pure unconditional span override. Anti-phone aware
# (decode maps "!p"->"p" via ID2REAL).  beta + m are swept and chosen by bootstrap.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import FOUNDATION, CELL, replace_in, write_notebook

# ---- modify cell 9: merged speaker-relative + voice-quality prosody (PITCH_DIM 2 -> 7) ----
cell9 = CELL[9]
cell9 = replace_in(
    cell9,
    'PITCH_DIM = 2       # [normalized log-F0, delta log-F0]  (tone = pitch level + contour)',
    'PITCH_DIM = 7       # [tone-shape, register, dreg, log-energy, voicing, zcr-creak, HNR]')

old_fn = '''def pitch_features(wav):
    # per-frame F0 via NCCF (torchaudio), normalized per-utterance + delta.
    # Returns (Fp, PITCH_DIM); the model interpolates this to the acoustic length.
    t = torch.from_numpy(np.ascontiguousarray(wav)).float().unsqueeze(0)
    try:
        f0 = torchaudio.functional.detect_pitch_frequency(
            t, SR, frame_time=0.02, freq_low=60, freq_high=400).squeeze(0).numpy()
    except Exception:
        return np.zeros((max(1, len(wav)//HOP), PITCH_DIM), np.float32)
    logf0 = np.log(np.clip(f0, 1e-3, None))
    logf0 = (logf0 - logf0.mean()) / (logf0.std() + 1e-6)
    delta = np.concatenate([[0.0], np.diff(logf0)]).astype(np.float32)
    return np.stack([logf0.astype(np.float32), delta], axis=1)'''

new_fn = '''def _frame_sig(wav, n_frames, hop=HOP, win=400):
    out = np.zeros((n_frames, win), np.float32)
    for i in range(n_frames):
        seg = wav[i*hop:i*hop+win]
        out[i, :len(seg)] = seg
    return out

def pitch_features(wav):
    # Merged tone representation (~50 fps), interpolated + gate-fused by the model.
    # Speaker-RELATIVE (register-invariant) F0 + register-FREE tone shape attack the
    # train->test speaker shift; voice-quality (energy/voicing/creak/HNR) separates
    # the tone pairs that share an F0 contour but differ by glottalization. Returns (Fp, 7).
    t = torch.from_numpy(np.ascontiguousarray(wav)).float().unsqueeze(0)
    try:
        f0 = torchaudio.functional.detect_pitch_frequency(
            t, SR, frame_time=0.02, freq_low=60, freq_high=400).squeeze(0).numpy()
    except Exception:
        return np.zeros((max(1, len(wav)//HOP), PITCH_DIM), np.float32)
    n = len(f0); fr = _frame_sig(wav, n); win = fr.shape[1]
    voiced = (f0 > 1.0).astype(np.float32)
    logf0 = np.log(np.clip(f0, 1e-3, None))
    vm = voiced > 0
    mu = logf0[vm].mean() if vm.any() else logf0.mean()
    sd = (logf0[vm].std() if vm.any() else logf0.std()) + 1e-6
    reg = ((logf0 - mu) / sd) * voiced                         # speaker-relative register
    k = 7                                                      # ~150 ms baseline window
    padd = np.pad(reg, (k//2, k//2), mode="edge")
    base = np.convolve(padd, np.ones(k)/k, mode="valid")[:len(reg)]
    shape = (reg - base).astype(np.float32)                    # register-free tone shape
    dreg = np.concatenate([[0.0], np.diff(reg)]).astype(np.float32)
    energy = np.log(np.maximum((fr**2).mean(1), 1e-8))
    energy = (energy - energy.mean()) / (energy.std() + 1e-6)
    zcr = (np.abs(np.diff(np.sign(fr), axis=1)) > 0).mean(1).astype(np.float32)
    zcr = (zcr - zcr.mean()) / (zcr.std() + 1e-6)              # creak -> high+irregular
    hnr = np.zeros(n, np.float32)
    for i in range(n):
        s = fr[i] - fr[i].mean(); e0 = float((s*s).sum()) + 1e-8
        ac = np.correlate(s, s, mode="full")[win-1:]
        lo, hi = 32, min(267, len(ac)-1)                       # ~60..500 Hz lags
        hnr[i] = ac[lo:hi].max()/e0 if hi > lo else 0.0
    return np.stack([shape, reg.astype(np.float32), dreg, energy.astype(np.float32),
                     voiced, zcr, hnr], axis=1).astype(np.float32)'''

cell9 = replace_in(cell9, old_fn, new_fn)

# ---- run-training cell (out_name=exp_tone) ----
run_cell = r'''
# ============================================================================
# CELL TONE-run - train Stage A with the merged prosody + voice-quality features.
# The auxiliary tone head now sees register-relative F0 + glottalization cues,
# which is exactly what the span override/diagnosis-prior pool at decode time.
# Bump epochs for the real run. (To stack on synthetic errors, run the main
# notebook's Stage B with these same features; here we isolate the tone subsystem.)
# ============================================================================
core, best = train_full(epochs=40, bs=16, out_name="exp_tone")
core.load_state_dict(torch.load(WORK_DIR / "exp_tone.pt", map_location=DEVICE))
model = core
print("loaded best exp_tone checkpoint | greedy public-test:", best)
'''

# ---- experiment cell: span-pooled tone override + confusion prior, confidence-gated ----
exp_cell = r'''
# ============================================================================
# CELL TONE - SPAN-POOLED TONE OVERRIDE + CONFUSION-PRIOR DIAGNOSIS (the experiment).
# (1) main CTC head -> base hypothesis (carries PER + segmental detection);
# (2) force-align canonical -> per-canon-phone frame span;
# (3) pool the tone-head posteriors over each tone-bearing canonical span;
# (4) re-rank tones by  pooled_posterior * P(realized|canonical)**beta  (prior from
#     TRAIN tone-only subs), then overwrite the rime's tone digit IF the winner beats
#     the hypothesis's CURRENT tone by margin m (gate that protects clean speech).
# Cache once, sweep (beta, m), pick by bootstrap. beta=0,m=0 == pure span override.
# ============================================================================
import numpy as np, pandas as pd
from collections import defaultdict
TONE_COLS = [TONE2ID[t] for t in TONES]            # posterior columns for tones 0..5

# --- tone-confusion prior P(realized | canonical) from TRAIN tone-only subs (no dev leak) ---
conf = defaultdict(lambda: np.ones(6, np.float64))  # +1 Laplace smoothing
for canon, trans in zip(train_df["canon_ph"], train_df["trans_ph"]):
    for op, r, h in align_phones(canon, trans):
        if op == "S" and r is not None and h is not None:
            rb, rt = base_tone(r); hb, ht = base_tone(h)
            if rt is not None and ht is not None and rb == hb:
                conf[rt][int(ht)] += 1.0
PRIOR_MAT = {}
for c in TONES:
    v = conf[c].copy(); v[int(c)] = max(v[int(c)], v.max())   # never penalize staying correct
    PRIOR_MAT[int(c)] = v / v.sum()
print("tone confusion prior (rows=canonical tone, cols=realized 0..5):")
for c in TONES: print(f"  {c}:", PRIOR_MAT[int(c)].round(3))

@torch.no_grad()
def cache_tone(core, frame, root):
    core.eval(); fr = frame.reset_index(drop=True); cache = []
    for _, row in tqdm(fr.iterrows(), total=len(fr), desc="cache tone posteriors"):
        wav = load_wav(root, row["path"])
        a = feat_ex(wav, sampling_rate=SR, return_tensors="pt", return_attention_mask=True)
        iv = a["input_values"].to(DEVICE); am = a["attention_mask"].to(DEVICE)
        cn = torch.tensor([list(row["canon_ids"])], device=DEVICE)
        cp = torch.zeros((1, len(row["canon_ids"])), dtype=torch.bool, device=DEVICE)
        pf = torch.from_numpy(pitch_features(wav)).unsqueeze(0).to(DEVICE) if USE_PITCH else None
        logits, tone = core(iv, am, cn, cp, pitch=pf)
        lp = torch.log_softmax(logits[0].float(), -1).cpu()
        tps = torch.softmax(tone[0].float(), -1).cpu().numpy()        # (T, N_TONE)
        hyp_ids, prev = [], -1
        for t in lp.argmax(-1).tolist():
            if t != prev and t != BLANK_ID: hyp_ids.append(t)
            prev = t
        hyp_ph = [ID2REAL[i] for i in hyp_ids]                        # anti-phone -> real phone
        spans = ctc_forced_align(lp, list(row["canon_ids"]))
        aln = align_phones(row["canon_ph"], hyp_ph); ci = hi = -1; h2c = {}
        for op, r, h in aln:
            if op in ("=", "S"): ci += 1; hi += 1; h2c[hi] = ci
            elif op == "D":      ci += 1
            elif op == "I":      hi += 1
        slots = []   # (hyp_index, base, canon_tone_int, current_tone_int, pooled_posterior[6])
        for i, ph in enumerate(hyp_ph):
            b, t = base_tone(ph)
            if t is None: continue
            k = h2c.get(i)
            if k is None or k >= len(spans): continue
            cb, ct = base_tone(row["canon_ph"][k])
            if ct is None: continue
            s, e, _ = spans[k]
            if s is None: continue
            seg = tps[s:e+1][:, TONE_COLS]
            if seg.shape[0] == 0: continue
            slots.append((i, b, int(ct), int(t), seg.mean(0) + 1e-8))
        cache.append(dict(id=row["id"], canon_ph=row["canon_ph"], trans_ph=row["trans_ph"],
                          hyp_ph=hyp_ph, slots=slots))
    return cache

def decode_tone(item, beta, margin):
    hyp = list(item["hyp_ph"])
    for i, b, ct, cur, pooled in item["slots"]:
        w = pooled * (PRIOR_MAT[ct] ** beta)        # diagnosis prior keyed on canonical tone
        new = int(w.argmax())
        if new != cur and (w[new] - w[cur]) >= margin:   # confidence gate
            hyp[i] = f"{b}-{new}"
    return hyp

def score_at(cache, beta, m):
    recs = [dict(canon_ph=c["canon_ph"], trans_ph=c["trans_ph"],
                 hyp_ph=decode_tone(c, beta, m)) for c in cache]
    return score_mdd(recs, verbose=False)

cache = cache_tone(model, test_df, TEST_ROOT)
BETAS  = [0.0, 0.5, 1.0, 2.0]
MARGINS = [0.0, 0.1, 0.2, 0.3]
grid = []
print("beta x margin sweep (F1 / DER / SCORE):")
for beta in BETAS:
    for m in MARGINS:
        a = score_at(cache, beta, m); grid.append((a["score"], beta, m))
        print(f"  beta={beta:>4.2f} m={m:>3}  F1={a['f1']:.4f} R={a['recall']:.3f} "
              f"P={a['precision']:.3f} DER={a['der']:.4f} PER={a['per']:.4f} SCORE={a['score']:.4f}")
b = max(grid); print(f"public-test best: score={b[0]:.4f} beta={b[1]} m={b[2]} | (beta=0,m=0 == pure span override)")

# robustness: 718 dev + HIDDEN final test -> bootstrap the (beta,m) argmax.
import collections
BM = [(beta, m) for beta in BETAS for m in MARGINS]
rng = np.random.default_rng(0); N = len(cache); picks = []
for _ in range(200):
    idx = rng.integers(0, N, N); sub = [cache[i] for i in idx]
    picks.append(max(range(len(BM)), key=lambda j: score_at(sub, BM[j][0], BM[j][1])["score"]))
j = collections.Counter(picks).most_common(1)[0][0]
CH_BETA, CH_M = BM[j]
print(f"bootstrap modal config: beta={CH_BETA} m={CH_M}")
subs = [dict(id=c["id"], predict=" ".join(decode_tone(c, CH_BETA, CH_M))) for c in cache]
pd.DataFrame(subs, columns=["id", "predict"]).to_csv(WORK_DIR / "submission_exp_tone.csv", index=False)
print(f"wrote submission_exp_tone.csv at beta={CH_BETA} m={CH_M}")
'''


# ===================== NEW CELL - PRIVATE (final) test inference ==============
private_cell = r'''
# ============================================================================
# CELL PRIVATE - run the exp_tone pipeline on the PRIVATE (final-ranking) test
# and emit the THREE submissions. Requires the trained `model` + cache_tone /
# decode_tone / PRIOR_MAT / CH_BETA / CH_M from CELL TONE above.
#
# The private metadata ships id,path,canonical(PHONEMES) and NO transcript, so
# it CANNOT be scored locally. Submission format (README_submission.md): columns
# id,path,predict, the SAME 856 rows/order as private_test_submission.csv, the
# file named results.csv, zipped, uploaded to AIHub (one zip per submission).
#
# Three bets across the detection-aggressiveness spectrum (we can't measure the
# private distribution, so spread risk). On the PUBLIC test (official evaluate.py):
#   - copy-canonical (do nothing) = 0.4971  <- the floor; DER defaults to 0
#   - exp_tone full               = 0.5059  <- beats the floor (DER 0.43)
# The private test is 79% long sentences (vs 67% public) -> the long-domain FP
# risk is higher, so the floor and the short-only hedge matter more here.
#   sub1 exp_tone full       (most aggressive: detect everywhere)
#   sub2 copy-canonical      (the 0.497 floor: detect nothing)
#   sub3 exp_tone short-only  (detect short minimal-pairs, revert long sentences)
# ============================================================================
import pandas as pd, glob, zipfile
from pathlib import Path

# locate the private test folder (auto-find under /kaggle/input; else local)
_cands = ["private-test/MDD-Challenge-2025-private-test",
          "/kaggle/input/mdd-private-test/MDD-Challenge-2025-private-test"]
_cands += [str(Path(p).parent.parent)
           for p in glob.glob("/kaggle/input/**/private_test_submission.csv", recursive=True)]
PRIVATE_ROOT = next((Path(c) for c in _cands
                     if (Path(c) / "metadata" / "private_test_submission.csv").exists()), None)
assert PRIVATE_ROOT is not None, "set PRIVATE_ROOT to the dir holding metadata/ and audio_data/"
print("private root:", PRIVATE_ROOT)

priv = pd.read_csv(PRIVATE_ROOT / "metadata" / "private_test_submission.csv")
priv["canon_ph"]  = priv["canonical"].apply(tokenize_phones)
priv["canon_ids"] = priv["canon_ph"].apply(lambda seq: [PHONE2ID.get(p, BLANK_ID) for p in seq])
priv["trans_ph"]  = priv["canon_ph"]            # dummy: decode/score never read it on private
_oov = sorted({p for seq in priv["canon_ph"] for p in seq if p not in PHONE2ID})
n_short = int((priv["canon_ph"].apply(len) <= 6).sum())
print(f"private: {len(priv)} utts | short(<=6)={n_short} long(>6)={len(priv)-n_short} | OOV phones={_oov}")

BETA = globals().get("CH_BETA", 0.0); M = globals().get("CH_M", 0.0)
print(f"decoding private with the bootstrap-chosen operating point: beta={BETA} m={M}")

pcache = cache_tone(model, priv, PRIVATE_ROOT)          # cache in priv row order
preds_full = [decode_tone(c, BETA, M) for c in pcache]  # aligned to priv.iloc[i]
assert len(preds_full) == len(priv), "cache/priv length mismatch"

def emit(name, choose):
    rows = []; changed = 0
    for i in range(len(priv)):
        r = priv.iloc[i]; canon = list(r["canon_ph"]); pred = choose(i, canon)
        changed += int(pred != canon)
        rows.append(dict(id=r["id"], path=r["path"], predict=" ".join(pred)))
    df = pd.DataFrame(rows, columns=["id", "path", "predict"])
    assert len(df) == len(priv) and list(df.columns) == ["id", "path", "predict"]
    csv = Path(WORK_DIR) / (name + "_results.csv"); df.to_csv(csv, index=False, encoding="utf-8")
    zp = Path(WORK_DIR) / (name + ".zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(csv, arcname="results.csv")             # the inner file MUST be results.csv
    print(f"  {name:24s}: {len(df)} rows | {changed:4d} utts != canonical | -> {zp.name} (results.csv)")
    return df

print("writing the 3 private submissions (each zip contains results.csv):")
emit("sub1_exptone_full",    lambda i, canon: preds_full[i])
emit("sub2_copy_canonical",  lambda i, canon: canon)
emit("sub3_exptone_short",   lambda i, canon: preds_full[i] if len(canon) <= 6 else canon)
print("DONE. Download each .zip from /kaggle/working and submit on AIHub (one per submission).")
'''


# cell9 (PITCH_DIM=7 features) and exp_cell (span-override decode) are module-level so
# sibling builders (e.g. build_exp_tone_stageB.py) can import + reuse them verbatim.
if __name__ == "__main__":
    cells = FOUNDATION[:8] + [cell9] + FOUNDATION[9:11] + [CELL[12], run_cell, CELL[14], CELL[15], exp_cell, private_cell]
    write_notebook(cells, Path(__file__).resolve().parent / "exp_tone.ipynb")
