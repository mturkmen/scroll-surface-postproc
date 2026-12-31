"""OME-Zarr checks on synthetic sheets. Skipped when zarr is not installed."""
import os
import sys

import numpy as np
import pytest

zarr = pytest.importorskip("zarr")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import omezarr as oz
from surface_postproc import clean


def sheets():
    z, y, x = np.mgrid[:96, :160, :160]
    prob = np.zeros(z.shape, np.float32)
    for c in (20, 48, 76):
        d = np.abs(z - (c + 5 * np.sin(x / 20)))
        prob = np.maximum(prob, 0.95 * np.exp(-(d / 2.2) ** 4))
    prob[:, 60:80, 60:80] *= 0.45                      # weak area
    prob[2:5, 100:103, 100:103] = 0.9                  # speck
    return np.round(prob * 255).astype(np.uint8)


def write(path, data, fmt):
    group = zarr.open_group(str(path), mode="w", zarr_format=fmt)
    group.create_array("0", shape=data.shape, chunks=(64,) * 3, dtype=data.dtype)[:] = data
    ms = [{"axes": [{"name": n, "type": "space"} for n in "zyx"], "datasets": [
        {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [2.0, 2.0, 2.0]}]}]}]
    if fmt == 2:
        group.attrs["multiscales"] = ms
    else:
        group.attrs["ome"] = {"version": "0.5", "multiscales": ms}
    return str(path)


@pytest.mark.parametrize("fmt", [2, 3])
def test_blocks_give_the_same_mask_as_the_whole_volume(tmp_path, fmt):
    data = sheets()
    oz.clean_zarr(write(tmp_path / "p.zarr", data, fmt), str(tmp_path / "m.zarr"), block=64, halo=32, chunk=32)
    mask = zarr.open_group(str(tmp_path / "m.zarr"), mode="r")["0"][:]
    assert set(np.unique(mask)) == {0, 255}
    assert np.array_equal(mask > 0, clean(data / np.float32(255)))


def test_crop_keeps_its_place_in_the_scroll(tmp_path):
    data = sheets()
    oz.clean_zarr(write(tmp_path / "p.zarr", data, 2), str(tmp_path / "m.zarr"), crop="0:64,32:160,:", block=64, chunk=32)
    group = zarr.open_group(str(tmp_path / "m.zarr"), mode="r")
    assert group["0"].shape == (64, 128, 160) and group["1"].shape == (32, 64, 80)
    steps = group.attrs["multiscales"][0]["datasets"][0]["coordinateTransformations"]
    assert steps[0]["scale"] == [2, 2, 2] and steps[1]["translation"] == [0, 64, 0]
    assert np.array_equal(group["0"][:] > 0, clean(data[:64, 32:] / np.float32(255)))


def test_existing_output_is_not_overwritten(tmp_path):
    source = write(tmp_path / "p.zarr", sheets(), 2)
    oz.clean_zarr(source, str(tmp_path / "m.zarr"), block=64, chunk=32)
    with pytest.raises(Exception):
        oz.clean_zarr(source, str(tmp_path / "m.zarr"), block=64, chunk=32)
