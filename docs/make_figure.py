"""Draws docs/example.png from synthetic sheets (no scroll data)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from surface_postproc import clean

rng = np.random.default_rng(0)
z, y, x = np.mgrid[:80, :120, :120]
prob = np.zeros(z.shape, np.float32)
for c in (18, 38, 58):
    d = np.abs(z - (c + 4 * np.sin(x / 18) + 2 * np.cos(y / 25)))
    prob = np.maximum(prob, 0.92 * np.exp(-(d / 2.2) ** 4))
weak = ndi.gaussian_filter(rng.normal(size=prob.shape), 7)
prob *= np.where(weak > 1.1 * weak.std(), 0.45, 1.0)
for _ in range(14):
    a, b, c = rng.integers(4, 74), rng.integers(4, 114), rng.integers(4, 114)
    prob[a:a + 4, b:b + 4, c:c + 4] = np.maximum(prob[a:a + 4, b:b + 4, c:c + 4], 0.8)
plain, ours = prob > 0.5, clean(prob)
k = max(range(120), key=lambda i: (ours[:, i] & ~plain[:, i]).sum() + (plain[:, i] & ~ours[:, i]).sum())
fig, ax = plt.subplots(1, 3, figsize=(12, 3.1))
for a, im, t in zip(ax, (prob[:, k], plain[:, k], ours[:, k]),
                    ("Surface probability (synthetic)", "Cut at 0.5", "After the clean-up")):
    a.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="nearest"); a.set_title(t, fontsize=11); a.axis("off")
fig.tight_layout(); fig.savefig(os.path.join(os.path.dirname(__file__), "example.png"), dpi=130)
