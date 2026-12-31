"""Post-processing for papyrus surface predictions (Vesuvius Challenge).

Turns the surface probability map of the public m7 nnU-Net into a cleaner surface mask. No training.

    1. mirror   average the model output over mirrored copies of the CT volume (nnU-Net's own option)
    2. grow     hysteresis: start where p > 0.70, grow into connected voxels with p > 0.25
    3. plug     fill closed cavities and one-voxel holes
    4. clean    drop connected parts smaller than 500 voxels

Usage
    python surface_postproc.py predict  MODEL_DIR  CT.tif  PROB.npy      (GPU, needs nnunetv2)
    python surface_postproc.py clean    PROB.npy   MASK.tif              (CPU)
    python surface_postproc.py clean    PROB.zarr  MASK.zarr [LEVEL] [z0:z1,y0:y1,x0:x1]    (CPU, OME-Zarr, needs zarr)
    python surface_postproc.py score    MASK.tif   LABEL.tif             (needs topometrics)
    python surface_postproc.py selftest                                  (synthetic data only)

Credits
    Model    scrollprize/surface_m7_nnunet on Hugging Face (Apache-2.0), one network of the 1st-place
             solution of the Kaggle competition "Vesuvius Challenge - Surface Detection". Not included here.
    Ideas    hysteresis thresholding: Canny 1986 (scikit-image implementation). Hole plugging and removal of
             small parts were already used by the 1st-place team; our versions are our own code.
    Metric   topometrics, the organizers' official metric library. Not included here.
    Data     competition volumes, CC BY-NC 4.0. Not included here.
"""
import sys

import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage.filters import apply_hysteresis_threshold

LOW, HIGH, MIN_SIZE = 0.25, 0.70, 500          # chosen on 12 tuning volumes
CONN26 = np.ones((3, 3, 3), bool)


def predict(model_dir, ct):
    """Step 1. Surface probability of a CT volume (z, y, x), averaged over mirrored copies."""
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    net = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                          device=torch.device("cuda"), allow_tqdm=False)
    net.initialize_from_trained_model_folder(model_dir, use_folds=(0,), checkpoint_name="checkpoint_best.pth")
    _, prob = net.predict_single_npy_array(ct[None].astype(np.float32), {"spacing": [1., 1., 1.]}, None, None, True)
    return prob[1]


def plug(mask):
    """Step 3. Fill closed cavities, then background voxels that have surface on both sides along two axes."""
    mask = ndi.binary_fill_holes(mask)
    padded = np.pad(mask, 1)
    axes_closed = np.zeros(mask.shape, np.int8)
    for axis in range(3):
        before, after = [slice(1, -1)] * 3, [slice(1, -1)] * 3
        before[axis], after[axis] = slice(0, -2), slice(2, None)
        axes_closed += padded[tuple(before)] & padded[tuple(after)]
    return mask | (axes_closed >= 2)


def drop_small(mask, min_size):
    """Step 4. Remove 26-connected parts with fewer than min_size voxels."""
    parts, _ = ndi.label(mask, CONN26)
    size = np.bincount(parts.ravel())
    size[0] = 0
    return size[parts] >= min_size


def clean(prob, low=LOW, high=HIGH, min_size=MIN_SIZE):
    """Steps 2-4. Probability in [0, 1] -> boolean surface mask."""
    return drop_small(plug(apply_hysteresis_threshold(prob, low, high)), min_size)


def score(mask, label):
    """Official competition score (0.30 topology + 0.35 surface Dice + 0.35 VOI). Label value 2 is ignored."""
    from topometrics import compute_leaderboard_score
    return compute_leaderboard_score(
        predictions=mask.astype(np.uint8), labels=label, dims=(0, 1, 2), spacing=(1, 1, 1), surface_tolerance=2.0,
        voi_connectivity=26, voi_transform="one_over_one_plus", voi_alpha=0.3, combine_weights=(0.3, 0.35, 0.35),
        fg_threshold=None, ignore_label=2, ignore_mask=None)


def selftest():
    """Two synthetic sheets: one with a weak area and a one-voxel hole, plus a small speck of noise."""
    prob = np.zeros((48, 64, 64), np.float32)
    prob[12:15], prob[30:33] = 0.9, 0.9
    prob[12:15, 20:30, 20:30] = 0.4            # weak area: lost by a 0.5 threshold, kept by hysteresis
    prob[30:33, 40, 40] = 0.0                  # one-voxel hole through the sheet
    prob[40:43, 5:8, 5:8] = 0.9                # 27-voxel speck
    plain, ours = prob > 0.5, clean(prob)
    assert not plain[13, 25, 25] and ours[13, 25, 25], "weak area should be recovered"
    assert not plain[31, 40, 40] and ours[31, 40, 40], "hole should be plugged"
    assert plain[41, 6, 6] and not ours[41, 6, 6], "speck should be removed"
    assert ndi.label(ours, CONN26)[1] == 2, "the two sheets should stay apart"
    print("selftest passed")


if __name__ == "__main__":
    command, args = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if command == "predict":
        np.save(args[2], predict(args[0], tifffile.imread(args[1])).astype(np.float32))
    elif command == "clean" and args[1].rstrip("/").endswith(".zarr"):
        from omezarr import clean_zarr
        print(clean_zarr(args[0], args[1], int(args[2]) if len(args) > 2 else 0, args[3] if len(args) > 3 else None))
    elif command == "clean":
        tifffile.imwrite(args[1], clean(np.load(args[0])).astype(np.uint8), compression="zlib")
    elif command == "score":
        print(score(tifffile.imread(args[0]) > 0, tifffile.imread(args[1])))
    elif command == "selftest":
        selftest()
    else:
        print(__doc__)
