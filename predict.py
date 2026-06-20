#!/usr/bin/env python
"""
predict.py — decode with the trained exp_tone model + span-pooled tone override.

Two modes (script form of CELL TONE and CELL PRIVATE):

  --split public   Decode the labelled public test, sweep (beta, m) by bootstrap,
                   print the official-style score, and write:
                       work/submission_exp_tone.csv        (id, predict)
                       work/public_test_ground_truth.csv   (canonical, transcript)
                       checkpoint/operating_point.json     (chosen beta, m)
                   Score it with:  python evaluate.py \
                       work/public_test_ground_truth.csv work/submission_exp_tone.csv

  --split private  Decode the label-free private test and write the THREE
                   AIHub submissions, each a zip containing results.csv
                   (columns id, path, predict):
                       work/sub1_exptone_full.zip      (detect everywhere)
                       work/sub2_copy_canonical.zip    (the 0.497 do-nothing floor)
                       work/sub3_exptone_short.zip     (override short utts only)
                   Uses the (beta, m) from operating_point.json unless overridden.

Examples
--------
    python predict.py --split public
    python predict.py --split private
    python predict.py --split private --beta 0 --margin 0   # pure span override
"""
import argparse
import zipfile
from pathlib import Path


def _load_vocab(paths, data):
    """Load the saved vocab if present; else rebuild it from train UNION public."""
    if paths.vocab.exists():
        print("loading vocab ->", paths.vocab)
        return data.Vocab.load(paths.vocab)
    print("no saved vocab; rebuilding from train + public-test (must match training data)")
    tr = data.add_phone_cols(data.load_train(paths.train))
    pb = data.add_phone_cols(data.load_public(paths.public))
    vocab = data.Vocab.build([tr, pb])
    vocab.save(paths.vocab)
    print("saved rebuilt vocab ->", paths.vocab)
    return vocab


def _load_model(vocab, paths, dev, model):
    if not paths.ckpt.exists():
        raise FileNotFoundError(
            f"checkpoint not found: {paths.ckpt}\nTrain first with: python train.py")
    core = model.build_model(vocab, use_pitch=True, pitch_dim=7, use_tone=True, device=dev)
    try:
        model.load_checkpoint(core, str(paths.ckpt), device=dev)
    except RuntimeError as e:
        raise RuntimeError(
            f"failed to load {paths.ckpt} into a model sized to vocab={vocab.vocab_size}.\n"
            f"The checkpoint vocab and the rebuilt vocab disagree — make sure the SAME "
            f"train + public-test data is present (vocab is built from their phone union).\n"
            f"Original error: {e}") from e
    core.eval()
    return core


def run_public(args, config, data, model, decode):
    paths = config.make_paths(args.train_root, args.public_root, args.checkpoint_dir, args.work_dir)
    dev = config.device(args.device)
    vocab = _load_vocab(paths, data)
    core = _load_model(vocab, paths, dev, model)

    train_df = data.add_phone_cols(data.load_train(paths.train))
    public_df = data.encode_frame(
        data.add_phone_cols(data.load_public(paths.public)), vocab, has_transcript=True)
    prior = decode.build_tone_prior(train_df)

    cache = decode.cache_tone(core, public_df, paths.public, vocab, dev)
    beta, margin, _ = decode.sweep_operating_point(
        cache, prior, bootstrap=args.bootstrap, verbose=True)

    # final scored submission at the chosen operating point
    final = decode.score_at(cache, prior, beta, margin)
    print("\n=== public-test score at chosen operating point ===")
    decode.score_mdd([dict(canon_ph=c["canon_ph"], trans_ph=c["trans_ph"],
                           hyp_ph=decode.decode_tone(c, prior, beta, margin)) for c in cache],
                     verbose=True)

    import pandas as pd
    import json
    sub_rows = [dict(id=c["id"], predict=" ".join(decode.decode_tone(c, prior, beta, margin)))
                for c in cache]
    sub_csv = paths.work_dir / "submission_exp_tone.csv"
    pd.DataFrame(sub_rows, columns=["id", "predict"]).to_csv(sub_csv, index=False)

    gt_csv = paths.work_dir / "public_test_ground_truth.csv"
    public_df[["canonical", "transcript"]].to_csv(gt_csv, index=False)

    with open(paths.operating_point, "w") as f:
        json.dump({"beta": beta, "margin": margin, "public_score": final["score"]}, f, indent=2)

    print(f"\nwrote submission   -> {sub_csv}")
    print(f"wrote ground-truth -> {gt_csv}")
    print(f"wrote operating pt -> {paths.operating_point} (beta={beta}, m={margin})")
    print(f"\nscore it: python evaluate.py {gt_csv} {sub_csv}")


def run_private(args, config, data, model, decode):
    import pandas as pd
    import json
    paths = config.make_paths(args.train_root, args.public_root, args.checkpoint_dir, args.work_dir)
    priv_root = config.private_root(args.private_root)
    dev = config.device(args.device)
    vocab = _load_vocab(paths, data)
    core = _load_model(vocab, paths, dev, model)

    train_df = data.add_phone_cols(data.load_train(paths.train))
    prior = decode.build_tone_prior(train_df)

    # operating point: CLI override > saved json > pure span override (0, 0)
    if args.beta is not None and args.margin is not None:
        beta, margin = args.beta, args.margin
    elif paths.operating_point.exists():
        op = json.loads(paths.operating_point.read_text())
        beta, margin = op["beta"], op["margin"]
        print(f"loaded operating point: beta={beta} m={margin} (from {paths.operating_point})")
    else:
        beta, margin = 0.0, 0.0
        print("no operating_point.json; defaulting to beta=0 m=0 (pure span override). "
              "Run `predict.py --split public` first to tune it.")

    priv = pd.read_csv(priv_root / "metadata" / "private_test_submission.csv")
    priv = data.add_phone_cols(
        priv.assign(transcript=priv["canonical"]))  # placeholder; never read on private
    priv = data.encode_frame(priv, vocab, has_transcript=False, safe_canon=True)
    oov = sorted({p for seq in priv["canon_ph"] for p in seq if p not in vocab.phone2id})
    n_short = int((priv["canon_ph"].apply(len) <= 6).sum())
    print(f"private: {len(priv)} utts | short(<=6)={n_short} long(>6)={len(priv) - n_short} "
          f"| OOV phones={oov}")
    print(f"decoding private with beta={beta} m={margin}")

    cache = decode.cache_tone(core, priv, priv_root, vocab, dev)
    preds_full = [decode.decode_tone(c, prior, beta, margin) for c in cache]
    assert len(preds_full) == len(priv), "cache/priv length mismatch"

    def emit(name, choose):
        rows = []
        changed = 0
        for i in range(len(priv)):
            r = priv.iloc[i]
            canon = list(r["canon_ph"])
            pred = choose(i, canon)
            changed += int(pred != canon)
            rows.append(dict(id=r["id"], path=r["path"], predict=" ".join(pred)))
        df = pd.DataFrame(rows, columns=["id", "path", "predict"])
        assert len(df) == len(priv) and list(df.columns) == ["id", "path", "predict"]
        csv = paths.work_dir / (name + "_results.csv")
        df.to_csv(csv, index=False, encoding="utf-8")
        zp = paths.work_dir / (name + ".zip")
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(csv, arcname="results.csv")     # the inner file MUST be results.csv
        print(f"  {name:24s}: {len(df)} rows | {changed:4d} utts != canonical | -> {zp.name}")
        return df

    print("writing the 3 private submissions (each zip contains results.csv):")
    emit("sub1_exptone_full", lambda i, canon: preds_full[i])
    emit("sub2_copy_canonical", lambda i, canon: canon)
    emit("sub3_exptone_short", lambda i, canon: preds_full[i] if len(canon) <= 6 else canon)
    print(f"\nDONE. Upload each .zip from {paths.work_dir} to AIHub (one per submission).")


def main():
    ap = argparse.ArgumentParser(description="Decode + tone override -> submission.")
    ap.add_argument("--split", choices=["public", "private"], default="public",
                    help="public = score + tune; private = write the 3 AIHub zips.")
    ap.add_argument("--train-root", default=None)
    ap.add_argument("--public-root", default=None)
    ap.add_argument("--private-root", default=None)
    ap.add_argument("--checkpoint-dir", default=None)
    ap.add_argument("--work-dir", default=None, help="Where submissions are written (default: ./work).")
    ap.add_argument("--beta", type=float, default=None, help="Tone diagnosis-prior exponent (override).")
    ap.add_argument("--margin", type=float, default=None, help="Tone override confidence gate (override).")
    ap.add_argument("--bootstrap", type=int, default=200, help="Bootstrap resamples for (beta,m) sweep.")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if (args.beta is None) != (args.margin is None):
        ap.error("--beta and --margin must be given together (or neither).")

    from mdd import config, data, model, decode
    config.set_seed(args.seed)
    config.describe_device()

    if args.split == "public":
        run_public(args, config, data, model, decode)
    else:
        run_private(args, config, data, model, decode)


if __name__ == "__main__":
    main()
