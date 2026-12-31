"""
Zarr storage utilities for satellite data patches.

Stores cropped satellite patches into pre-allocated zarr arrays on GCS.
"""

import logging
import os
from collections.abc import Callable, MutableMapping
from datetime import datetime, timezone

import numpy as np
import xarray as xr
import zarr

logger = logging.getLogger(__name__)


def store_patch(
    fs_mapper: Callable[[str], MutableMapping],
    patch: xr.DataArray,
    patchlon: np.ndarray,
    patchlat: np.ndarray,
    storage_path: str,
    event_id: str,
    band_idx: int,
    dt_idx: int,
) -> None:
    """Store a satellite patch into a pre-allocated zarr array.

    The patch is written to ``<storage_path>/<event_id>/data`` at
    ``[dt_idx, band_idx]``. When ``band_idx`` is 0, the longitudes and
    latitudes are also written to bands 18 and 19 of the same timestep.

    Args:
        fs_mapper (Callable[[str], MutableMapping]): maps a path to a zarr
            store, e.g. ``gcsfs.GCSFileSystem().get_mapper``
        patch (xr.DataArray): satellite data for one band and timestep
        patchlon (np.ndarray): 2D longitude grid of the patch
        patchlat (np.ndarray): 2D latitude grid of the patch
        storage_path (str): root path of the zarr archive
        event_id (str): wildfire event identifier
        band_idx (int): spectral band index
        dt_idx (int): timestep index
    """
    data_path = os.path.join(storage_path, event_id, "data")
    arr = zarr.open_array(store=fs_mapper(data_path), dtype=np.float32)

    arr[dt_idx, band_idx, :, :] = patch.to_numpy()

    # store lon/lat on band 0 to avoid concurrent writes
    if band_idx == 0:
        arr[dt_idx, 18, :, :] = patchlon
        arr[dt_idx, 19, :, :] = patchlat


def format_sql_date(dt_str: str) -> datetime:
    """Parse a SQL-formatted datetime string into a timezone-aware datetime.

    Args:
        dt_str (str): datetime string like ``'2019-01-15 12:30:00'``

    Returns:
        datetime: the parsed datetime, in UTC
    """
    parts = dt_str.split(" ")
    date_parts = parts[0].split("-")
    time_parts = parts[1].split(":")
    return datetime(
        int(date_parts[0]),
        int(date_parts[1]),
        int(date_parts[2]),
        int(time_parts[0]),
        int(time_parts[1]),
        int(time_parts[2]),
        tzinfo=timezone.utc,
    )
