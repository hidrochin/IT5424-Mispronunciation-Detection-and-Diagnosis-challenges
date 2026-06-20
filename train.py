#!/usr/bin/env python
"""
train.py — fine-tune the exp_tone LingWav2Vec2 + tone model on a local GPU.

This is the script form of CELLs 1-13 of exp_tone.ipynb. It trains on the full
labelled train set, validates each epoch on the labelled public test, and saves
the best checkpoint (by public-test competition score) to checkpoint/exp_tone.pt
together with the phoneme vocabulary it was built with.

Examples
--------
    # Full run (the README's 0.5059 setting). Needs a CUDA GPU; ~2-3 h on 2x T4.
    python train.py --epochs 40 --batch-size 16

    # Quick smoke test on CPU (1 epoch, tiny batch) just to check wiring:
    python train.py --epochs 1 --batch-size 2 --device cpu

    # Point at a custom dataset layout:
    python train.py --train-root /data/train-set --public-root /data/public-test

After training, run:  python predict.py --split public   (scores + picks beta,m)
"""
import argparse


def main():
    ap = argparse.ArgumentParser(description="Train the exp_tone MDD model.")
    ap.add_argument("--train-root", default=None,
                    help="MDD training-set dir (holds metadata/ and audio_data/). Auto-detected if omitted.")
    ap.add_argument("--public-root", default=None,
                    help="MDD public-test dir (used as the dev set). Auto-detected if omitted.")
    ap.add_argument("--checkpoint-dir", default=None,
                    help="Where to write exp_tone.pt + phoneme_vocab.json (default: ./checkpoint).")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1, help="Gradient accumulation steps.")
    ap.add_argument("--lr", type=float, default=3e-5, help="Backbone (wav2vec2) learning rate.")
    ap.add_argument("--head-lr", type=float, default=5e-4, help="New-head learning rate.")
    ap.add_argument("--tone-weight", type=float, default=0.3, help="Auxiliary tone CTC loss weight.")
    ap.add_argument("--warmup-plain", type=int, default=1,
                    help="Epochs of plain CTC before switching to focal CTC.")
    ap.add_argument("--init-from", default=None, help="Warm-start from an existing checkpoint.")
    ap.add_argument("--device", default=None, help="Force 'cuda' or 'cpu' (default: auto).")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # heavy imports AFTER argparse so `--help` works without torch installed
    from mdd import config, data
    from mdd.trainer import train_exp_tone

    config.set_seed(args.seed)
    paths = config.make_paths(args.train_root, args.public_root, args.checkpoint_dir)
    dev = config.device(args.device)
    config.describe_device()
    print("paths:")
    print("  train  :", paths.train)
    print("  public :", paths.public)
    print("  ckpt   :", paths.ckpt)

    # ---- load + prepare data --------------------------------------------------
    train_df = data.add_phone_cols(data.load_train(paths.train))
    public_df = data.add_phone_cols(data.load_public(paths.public))
    print(f"train: {train_df.shape} | public-test: {public_df.shape}")

    # vocab is built from train UNION public-test so the head covers every phone
    # the dev set can present (mirrors the notebook). Saved next to the checkpoint
    # so predict.py reproduces the exact id ordering.
    vocab = data.Vocab.build([train_df, public_df])
    oov = (set(p for s in public_df["canon_ph"] for p in s)
           | set(p for s in public_df["trans_ph"] for p in s)) \
        - set(p for s in train_df["canon_ph"] for p in s) \
        - set(p for s in train_df["trans_ph"] for p in s)
    print(f"vocab: {vocab.vocab_size} ({vocab.n_real} real + {vocab.vocab_size - vocab.n_real} anti) "
          f"| N_TONE={vocab.n_tone} | phones in public not in train: {sorted(oov)}")
    vocab.save(paths.vocab)
    print("saved vocab ->", paths.vocab)

    train_df = data.encode_frame(train_df, vocab, has_transcript=True)
    public_df = data.encode_frame(public_df, vocab, has_transcript=True)

    # ---- train ----------------------------------------------------------------
    core, best = train_exp_tone(
        train_df, public_df, paths.train, paths.public, vocab, dev,
        checkpoint_path=str(paths.ckpt),
        epochs=args.epochs, bs=args.batch_size, accum=args.accum,
        lr=args.lr, head_lr=args.head_lr, tone_w=args.tone_weight,
        warmup_plain=args.warmup_plain, init_from=args.init_from,
    )
    print(f"\nDONE. best public-test score={best['score']:.4f} at epoch {best.get('ep')}")
    print(f"checkpoint: {paths.ckpt}")
    print("next: python predict.py --split public   # sweeps (beta,m), scores, writes submission")


if __name__ == "__main__":
    main()
