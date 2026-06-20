"""
Audio I/O and the 7-dim tone/voice-quality feature contour (exp_tone, CELL 9).

The features are the highest-leverage domain lever for this tone-dominated test:
speaker-RELATIVE register and a register-FREE tone shape attack the train->test
speaker shift, while energy / voicing / creak / HNR separate the tone pairs that
share an F0 contour but differ by glottalisation.
"""
from pathlib import Path

import numpy as np
import torch
import torchaudio

from . import config

SR = config.SR
HOP = config.HOP
PITCH_DIM = config.PITCH_DIM


def load_wav(root, path):
    import soundfile as sf
    wav, sr = sf.read(str(Path(root) / path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR:
        wav = torchaudio.functional.resample(torch.from_numpy(wav), sr, SR).numpy()
    return wav


def _frame_sig(wav, n_frames, hop=HOP, win=400):
    out = np.zeros((n_frames, win), np.float32)
    for i in range(n_frames):
        seg = wav[i * hop:i * hop + win]
        out[i, :len(seg)] = seg
    return out


def pitch_features(wav):
    """
    Merged tone representation (~50 fps), interpolated + gate-fused by the model.
    Returns (n_frames, 7):
        [tone-shape, register, dreg, log-energy, voicing, zcr-creak, HNR].
    """
    t = torch.from_numpy(np.ascontiguousarray(wav)).float().unsqueeze(0)
    try:
        f0 = torchaudio.functional.detect_pitch_frequency(
            t, SR, frame_time=0.02, freq_low=60, freq_high=400).squeeze(0).numpy()
    except Exception:
        return np.zeros((max(1, len(wav) // HOP), PITCH_DIM), np.float32)
    n = len(f0)
    fr = _frame_sig(wav, n)
    win = fr.shape[1]
    voiced = (f0 > 1.0).astype(np.float32)
    logf0 = np.log(np.clip(f0, 1e-3, None))
    vm = voiced > 0
    mu = logf0[vm].mean() if vm.any() else logf0.mean()
    sd = (logf0[vm].std() if vm.any() else logf0.std()) + 1e-6
    reg = ((logf0 - mu) / sd) * voiced                         # speaker-relative register
    k = 7                                                      # ~150 ms baseline window
    padd = np.pad(reg, (k // 2, k // 2), mode="edge")
    base = np.convolve(padd, np.ones(k) / k, mode="valid")[:len(reg)]
    shape = (reg - base).astype(np.float32)                    # register-free tone shape
    dreg = np.concatenate([[0.0], np.diff(reg)]).astype(np.float32)
    energy = np.log(np.maximum((fr ** 2).mean(1), 1e-8))
    energy = (energy - energy.mean()) / (energy.std() + 1e-6)
    zcr = (np.abs(np.diff(np.sign(fr), axis=1)) > 0).mean(1).astype(np.float32)
    zcr = (zcr - zcr.mean()) / (zcr.std() + 1e-6)              # creak -> high+irregular
    hnr = np.zeros(n, np.float32)
    for i in range(n):
        s = fr[i] - fr[i].mean()
        e0 = float((s * s).sum()) + 1e-8
        ac = np.correlate(s, s, mode="full")[win - 1:]
        lo, hi = 32, min(267, len(ac) - 1)                     # ~60..500 Hz lags
        hnr[i] = ac[lo:hi].max() / e0 if hi > lo else 0.0
    return np.stack([shape, reg.astype(np.float32), dreg, energy.astype(np.float32),
                     voiced, zcr, hnr], axis=1).astype(np.float32)
