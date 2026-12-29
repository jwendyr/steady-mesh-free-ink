"""Undo part of the blur of the listed 9 um scans before ink reading.

The filter is one fixed curve, gain against spatial frequency, the same for every scroll and every direction. It was
measured by comparing the listed scans of five scrolls with newer reconstructions of the same scans, on random blocks
that all lie below the reserved regions. Ink labels and ink predictions play no part in it."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PAD = 24


class Sharpen:
    """Call it on a cube of CT values (0 = no data). Uses only the voxels of that cube."""

    def __init__(self, side=256, device="cuda", path=Path(__file__).with_name("sharpen_iso.npz")):
        curve = np.load(path)
        n = side + 2 * PAD
        k = np.fft.fftfreq(n) ** 2
        radius = np.sqrt(k[:, None, None] + k[None, :, None] + np.fft.rfftfreq(n)[None, None] ** 2)
        self.gain = torch.from_numpy(np.interp(radius, curve["k"], curve["gain"])).float().to(device)

    @torch.inference_mode()
    def __call__(self, raw):
        ct, data = raw.float(), raw > 0
        if not data.any():
            return ct
        mean = ct[data].mean()
        padded = F.pad(torch.where(data, ct, mean)[None, None] - mean, (PAD,) * 6, mode="reflect")[0, 0]
        sharp = torch.fft.irfftn(torch.fft.rfftn(padded) * self.gain, s=padded.shape) + mean
        inner = sharp[PAD:-PAD, PAD:-PAD, PAD:-PAD]
        return torch.where(data, inner.round().clamp(1, 255), 0.0)
