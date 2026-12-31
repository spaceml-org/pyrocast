"""Tests for pyrocast.loaders (the parts that need no network access)."""

import numpy as np
import xarray as xr
from pyproj import CRS, Transformer

from pyrocast.loaders.satellite.goes_himawari import crop_lonlats

# Himawari full-disk projection, as in the AHI area definitions of satpy
HIMAWARI = CRS.from_proj4(
    "+proj=geos +lon_0=140.7 +h=35785863 +a=6378137 +b=6356752.3 +units=m"
)


def _crop(lat, lon, n, step):
    """n x n crop centred on (lat, lon), pixels of `step` metres, y descending."""
    x0, y0 = Transformer.from_crs("EPSG:4326", HIMAWARI, always_xy=True).transform(
        lon, lat
    )
    offsets = (np.arange(n) - n / 2 + 0.5) * step
    return xr.DataArray(
        np.zeros((n, n)),
        dims=("y", "x"),
        coords={"y": y0 - offsets, "x": x0 + offsets},
    )


def _km(lon_a, lat_a, lon_b, lat_b):
    """Great-circle distance in km."""
    lon_a, lat_a, lon_b, lat_b = map(np.radians, (lon_a, lat_a, lon_b, lat_b))
    a = (
        np.sin((lat_b - lat_a) / 2) ** 2
        + np.cos(lat_a) * np.cos(lat_b) * np.sin((lon_b - lon_a) / 2) ** 2
    )
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def test_crop_lonlats_matches_crop_shape_and_centre():
    crop = _crop(-30.0, 145.0, 200, 1000.0)
    lon, lat = crop_lonlats(crop, HIMAWARI)
    assert lon.shape == lat.shape == crop.shape
    centre_lon = lon[99:101, 99:101].mean()
    centre_lat = lat[99:101, 99:101].mean()
    assert _km(centre_lon, centre_lat, 145.0, -30.0) < 1.5
    # north at the top (y descending), east to the right
    assert lat[0, 100] > lat[-1, 100]
    assert lon[100, -1] > lon[100, 0]


def test_crop_lonlats_follows_coarsening():
    """B03 is coarsened from 0.5 km: lon/lat must cover the coarsened crop."""
    fine = _crop(-30.0, 145.0, 400, 500.0)
    coarse = fine.coarsen(x=2, y=2, boundary="trim").mean()
    lon, lat = crop_lonlats(coarse, HIMAWARI)
    assert lon.shape == coarse.shape == (200, 200)
    # pixel spacing on the ground is that of the coarsened grid, not 0.5 km
    spacing = _km(lon[100, 100], lat[100, 100], lon[100, 101], lat[100, 101])
    assert 0.8 < spacing < 1.6
    width = _km(lon[100, 0], lat[100, 0], lon[100, -1], lat[100, -1])
    assert 160 < width < 320


def test_crop_lonlats_follows_flipped_y():
    crop = _crop(-30.0, 145.0, 50, 1000.0)
    flipped = crop.reindex(y=list(reversed(crop.y)))
    _, lat = crop_lonlats(crop, HIMAWARI)
    _, lat_flipped = crop_lonlats(flipped, HIMAWARI)
    np.testing.assert_allclose(lat_flipped, lat[::-1])
