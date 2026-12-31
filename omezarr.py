"""OME-Zarr input and output for surface_postproc.py. Needs zarr >= 3 (and fsspec + aiohttp to read from a URL).

Reads OME-Zarr 0.4 (zarr v2, the format of the Vesuvius Challenge data portal) and 0.5 (zarr v3).
Writes OME-Zarr 0.4: uint8 mask, 0 = background, 255 = surface, with smaller copies for viewers.
"""
import itertools

import numpy as np
import zarr
from numcodecs import Blosc

from surface_postproc import HIGH, LOW, MIN_SIZE, clean


def open_level(path, level=0):
    """Returns (array, voxel scale, translation) of one resolution level. Coordinates are (z, y, x)."""
    node = zarr.open(path, mode="r")
    if isinstance(node, zarr.Array):
        return node, [1.0] * 3, [0.0] * 3
    attrs = dict(node.attrs)
    multiscale = attrs.get("ome", attrs)["multiscales"][0]
    dataset = multiscale["datasets"][level]
    scale, shift = [1.0] * 3, [0.0] * 3
    for step in dataset.get("coordinateTransformations", []) + multiscale.get("coordinateTransformations", []):
        if step["type"] == "scale":
            scale = [a * b for a, b in zip(scale, step["scale"][-3:])]
            shift = [a * b for a, b in zip(shift, step["scale"][-3:])]
        elif step["type"] == "translation":
            shift = [a + b for a, b in zip(shift, step["translation"][-3:])]
    array = node[dataset["path"]]
    if array.ndim != 3:
        raise ValueError(f"expected a 3D (z, y, x) array, got shape {array.shape}")
    return array, scale, shift


def parse_crop(text, shape):
    """'z0:z1,y0:y1,x0:x1' -> three (start, stop) pairs. An empty side means the edge of the volume."""
    if not text:
        return [(0, n) for n in shape]
    pairs = []
    for part, n in zip(text.split(","), shape, strict=True):
        a, b = part.split(":")
        a, b = int(a or 0), min(int(b or n), n)
        if not 0 <= a < b:
            raise ValueError(f"empty crop {part!r} for an axis of length {n}")
        pairs.append((a, b))
    return pairs


def as_probability(block):
    """Integer volumes are scaled to 0-1 by the largest value of their type (255 for uint8)."""
    if block.dtype == bool:
        return block.astype(np.float32)
    if np.issubdtype(block.dtype, np.integer):
        return block.astype(np.float32) / np.iinfo(block.dtype).max
    return block.astype(np.float32)


def blocks(shape, size):
    for start in itertools.product(*[range(0, n, size) for n in shape]):
        yield [(a, min(a + size, n)) for a, n in zip(start, shape)]


def clean_zarr(source, target, level=0, crop=None, low=LOW, high=HIGH, min_size=MIN_SIZE, block=512, halo=64, chunk=128,
               max_levels=5):
    """Clean a surface probability OME-Zarr block by block and write the mask as a new OME-Zarr.

    Each block is read with a margin of `halo` voxels and only its inner part is written, so memory use depends on
    block + 2 * halo, not on the size of the scroll. A weak area whose only strong voxels lie outside the margin is
    not recovered; this is the one difference from cleaning the whole volume at once.
    """
    if block % chunk:
        raise ValueError("block must be a multiple of chunk")
    array, scale, shift = open_level(source, level)
    box = parse_crop(crop, array.shape)
    shape = tuple(b - a for a, b in box)
    group = zarr.open_group(target, mode="w-", zarr_format=2)      # refuses to overwrite an existing volume

    def new_level(index, size):
        return group.create_array(str(index), shape=size, chunks=(chunk,) * 3, dtype="uint8", fill_value=0,
                                  compressors=Blosc("zstd", clevel=3, shuffle=Blosc.SHUFFLE),
                                  chunk_key_encoding={"name": "v2", "separator": "/"})

    out, before, after = new_level(0, shape), 0, 0
    for core in blocks(shape, block):
        wide = [(max(a - halo, 0), min(b + halo, n)) for (a, b), n in zip(core, shape)]
        prob = as_probability(np.asarray(array[tuple(slice(a + o, b + o) for (a, b), (o, _) in zip(wide, box))]))
        if prob.max() <= high:
            continue
        inner = tuple(slice(a - w, b - w) for (a, b), (w, _) in zip(core, wide))
        mask = clean(prob, low, high, min_size)[inner]
        before, after = before + int((prob[inner] > 0.5).sum()), after + int(mask.sum())
        if mask.any():
            out[tuple(slice(a, b) for a, b in core)] = mask.astype(np.uint8) * 255

    datasets, factor = [], 1
    for index in range(max_levels):
        if index:
            if max(out.shape) <= chunk:
                break
            fine, factor = out, factor * 2
            out = new_level(index, tuple((n + 1) // 2 for n in fine.shape))
            for part in blocks(out.shape, chunk):                  # largest value of each 2 x 2 x 2 cell: sheets stay visible
                cell = np.asarray(fine[tuple(slice(2 * a, 2 * b) for a, b in part)])
                cell = np.pad(cell, [(0, n % 2) for n in cell.shape])
                z, y, x = (n // 2 for n in cell.shape)
                small = cell.reshape(z, 2, y, 2, x, 2).max(axis=(1, 3, 5))
                if small.any():
                    out[tuple(slice(a, b) for a, b in part)] = small
        datasets.append({"path": str(index), "coordinateTransformations": [
            {"type": "scale", "scale": [s * factor for s in scale]},
            {"type": "translation", "translation": [t + a * s + (factor - 1) * s / 2 for t, (a, _), s in zip(shift, box, scale)]}]})
    group.attrs["multiscales"] = [{"version": "0.4", "name": "surface", "type": "max",
                                   "axes": [{"name": n, "type": "space"} for n in "zyx"], "datasets": datasets}]
    group.attrs["surface_postproc"] = {"source": str(source), "level": level, "crop": [list(p) for p in box],
                                       "low": low, "high": high, "min_size": min_size, "block": block, "halo": halo}
    return {"shape": shape, "voxels_above_0.5": before, "voxels_after_cleaning": after}
