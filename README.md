# scroll-surface-postproc

Cleaner papyrus surfaces from the public m7 surface model, without new training.
A small post-processing tool for the [Vesuvius Challenge](https://scrollprize.org).

![Synthetic example: three sheets with weak areas](docs/example.png)

*Synthetic sheets, drawn with `docs/make_figure.py`. A cut at 0.5 breaks the weak areas; the clean-up keeps the sheets whole.*

## What it does

The public m7 network gives, for every voxel of a scroll scan, the probability that it lies on a papyrus surface. The usual next step is a cut at 0.5. This breaks weak parts of a sheet and leaves small holes. This tool replaces the cut with four short steps. The network is not changed.

1. **Mirror:** average the network output over mirrored copies of the scan.
2. **Grow:** start where the probability is above 0.70, then grow into connected voxels above 0.25.
3. **Plug:** fill closed cavities and one-voxel holes.
4. **Clean:** remove connected parts smaller than 500 voxels.

## Results

Labelled volumes of the Kaggle "Surface Detection" set, scored with the organizers' metric. The settings were chosen on 12 volumes, then tested once on 16 other volumes.

| Method | Score | Topology part |
|---|---|---|
| m7, cut at 0.5 | 0.6681 | 0.3646 |
| m7 + mirroring, cut at 0.5 | 0.6732 | 0.3660 |
| m7 + my earlier ridge method | 0.6937 | 0.4501 |
| m7 + plain hysteresis (0.35 / 0.60) | 0.6944 | 0.4503 |
| **m7 + all four steps** | **0.7041** | **0.4665** |

Gain over the plain cut: +0.036 (95% bootstrap interval 0.023 to 0.048), better on 15 of 16 volumes.

### By scroll

The 16 test volumes come from four scrolls (`scroll_id` in the competition's `train.csv`). The mean score goes up on all four.

| scroll_id | Test volumes | m7, cut at 0.5 | Plain hysteresis | All four steps | Better on |
|---|---|---|---|---|---|
| 34117 | 9 | 0.6505 | 0.6843 | **0.6960** | 9 of 9 |
| 26010 | 3 | 0.7567 | 0.7650 | **0.7686** | 2 of 3 |
| 26002 | 2 | 0.6376 | 0.6656 | **0.6767** | 2 of 2 |
| 35360 | 2 | 0.6446 | 0.6627 | **0.6712** | 2 of 2 |

Three scrolls have only 2 or 3 test volumes, so their rows are a check of direction, not a precise gain.

## Install

```bash
git clone https://github.com/mturkmen/scroll-surface-postproc
cd scroll-surface-postproc
pip install -r requirements.txt
python surface_postproc.py selftest
```

`predict` also needs a GPU, [nnunetv2](https://github.com/MIC-DKFZ/nnUNet) and the model folder of [`scrollprize/surface_m7_nnunet`](https://huggingface.co/scrollprize/surface_m7_nnunet). `score` needs `topometrics`, the organizers' metric library.

## Use

```bash
# 1. surface probability of a CT volume (GPU)
python surface_postproc.py predict MODEL_DIR ct.tif prob.npy

# 2. clean mask (CPU)
python surface_postproc.py clean prob.npy mask.tif

# 3. optional: official score against a label
python surface_postproc.py score mask.tif label.tif
```

### OME-Zarr

```bash
pip install "zarr>=3" fsspec aiohttp      # the last two only to read from a URL

# whole volume, or one resolution level and a crop (z0:z1,y0:y1,x0:x1)
python surface_postproc.py clean prob.zarr mask.zarr
python surface_postproc.py clean prob.zarr mask.zarr 0 7416:7800,7529:7913,6072:6456
```

- Reads OME-Zarr 0.4 (the format of the [data portal](https://scrollprize.org/data)) and 0.5, from a folder or a URL. Integer volumes are scaled to 0-1.
- Writes OME-Zarr 0.4: 0 = background, 255 = surface, with smaller copies for viewers. A crop keeps its position in the scroll.
- Works block by block, so a full scroll does not have to fit in memory. Each block is read with a margin of 64 voxels. A weak area whose strong voxels all lie outside that margin is not recovered.

Checked on 384-voxel crops of the public m7 surface volumes of four more scrolls, read directly from the data portal (about 19 s per crop, download included):

| Scroll | Volume shape (z, y, x) | Separate parts before | After |
|---|---|---|---|
| PHerc0268 | 14833, 12145, 12145 | 5107 | 58 |
| PHerc0841 | 19400, 7703, 7703 | 493 | 20 |
| PHerc0257 | 18872, 8388, 8388 | 1970 | 29 |
| PHerc0332 | 8398, 3941, 3941 | 155 | 14 |

On these crops the block-by-block result is identical to cleaning the crop at once. Note: the published volumes are already cut at 0.2 (values 0 and 255), so here only plugging and small-part removal act. Hysteresis needs the uncut probabilities. There are no labels for these crops, so the table shows that the tool runs on real scrolls, not that the surface is more correct.

From Python, for the output of any surface model:

```python
from surface_postproc import clean

mask = clean(prob)                                    # prob: float array (z, y, x) in [0, 1]
mask = clean(prob, low=0.25, high=0.70, min_size=500) # the same, with the settings written out
```

Arrays are in (z, y, x) order. The tests use synthetic data only: `pip install pytest && pytest`.

## Limits

- Most of the gain (+0.026) comes from hysteresis, a known technique. The 1st-place Kaggle team already used hole plugging and removal of small parts. This is not a new method.
- The last +0.010 mixes mirroring, wider thresholds, plugging and cleaning. These were not tested one by one, and there is no interval for it.
- m7 has most likely seen these volumes in training, so 0.704 is too high as an absolute number. Only the differences between rows are useful. There is no score on the hidden test set.
- Sheets that touch each other are not separated.
- The scores were measured on the competition's TIFF volumes. OME-Zarr input gives the same mask on the same data (see the tests), but there are no labels to score the full scrolls.

## What did not work

- **Repair network:** a small 3D U-Net that corrects the m7 output. On 4 check volumes it scored 0.692, against 0.704 for the four steps on the same volumes.
- **Pointing each voxel to the middle of its own sheet**, to separate touching sheets. It worked on synthetic sheets. On 4 real volumes, Dice fell from 0.78 to between 0.44 and 0.60. One reason is the labels: where sheets touch, the label is one piece too, so separating them cannot raise this score.

## Problems and ideas

Please open an [issue](https://github.com/mturkmen/scroll-surface-postproc/issues), with the command, the volume and the crop if you can.

## Credits

- Model: [`scrollprize/surface_m7_nnunet`](https://huggingface.co/scrollprize/surface_m7_nnunet) (Apache-2.0), part of the 1st-place Kaggle solution. Not included here.
- Metric: `topometrics`, by the organizers. Not included here.
- Data: Vesuvius Challenge, CC BY-NC 4.0. Not included here.
- Hysteresis thresholding: J. Canny, *A Computational Approach to Edge Detection*, IEEE TPAMI, 1986.

Written by Murat Türkmen, with help from an AI assistant (Claude).

## License

MIT, for the code in this repository. See [LICENSE](LICENSE).
