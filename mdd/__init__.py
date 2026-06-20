"""
mdd — Vietnamese MDD Challenge 2025 pipeline (exp_tone).

This package is the *script* form of the same LingWav2Vec2 + span-pooled tone
override system that ships as `exp_tone.ipynb`. The notebook is the single source
of truth for the cell layout; this package mirrors its logic 1:1 so the pipeline
can be run from a plain shell on a local GPU:

    python train.py      # fine-tune the model            (writes checkpoint/exp_tone.pt)
    python predict.py     # decode + tone override         (writes a submission CSV / zip)
    python evaluate.py    # official scorer (public test, gold available)

Every public-test number in the README (Score 0.5059) is reproducible from these
three scripts. See README.md > "Running locally with Python".
"""

from . import config  # noqa: F401

__all__ = ["config"]
