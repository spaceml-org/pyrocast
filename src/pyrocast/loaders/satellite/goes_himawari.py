"""
GOES and Himawari satellite data loading and cropping.

Loads GOES-16/17 ABI L1b and Himawari-8/9 AHI L1b data from AWS S3 via Satpy,
crops to a region of interest, and returns xarray DataArrays.
"""

import logging
from datetime import datetime

import numpy as np
import xarray as xr

logger = logging.getLogger(__name__)


def crop_lonlats(crop: xr.DataArray, crs) -> tuple[np.ndarray, np.ndarray]:
    """Longitude and latitude of every pixel of a cropped channel.

    They are computed from the projection coordinates x and y of the crop
    itself, so they stay aligned with the data after it has been coarsened,
    interpolated or flipped. The ``area`` attribute of a sliced channel still
    describes the full disk and cannot be used for this.

    Args:
        crop (xr.DataArray): cropped channel with 1D ``x`` and ``y``
            coordinates in metres of the projection
        crs: projection of x and y, e.g. ``chan_scn.attrs["area"].crs``

    Returns:
        tuple[np.ndarray, np.ndarray]: 2D longitude and latitude grids of shape
        (len(y), len(x)); pixels off the Earth's disk are inf
    """
    from pyproj import Transformer

    xx, yy = np.meshgrid(crop.x.values, crop.y.values)
    to_lonlat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    return to_lonlat.transform(xx, yy)


def get_goes_da(
    dt: datetime,
    lat: float,
    lon: float,
    channel: str,
    lat_height: int = 100,
    lon_width: int = 100,
    goes_num: int = 16,
    scan_mode: int = 3,
) -> tuple[xr.DataArray, np.ndarray, np.ndarray]:
    """Load a cropped GOES ABI full-disk channel from AWS S3.

    Args:
        dt (datetime): datetime of the scan to retrieve
        lat (float): central latitude of the region of interest
        lon (float): central longitude of the region of interest
        channel (str): channel name, e.g. ``'C01'``, ``'C02'``, ..., ``'C16'``
        lat_height (int): half-height of the crop in pixels
        lon_width (int): half-width of the crop in pixels
        goes_num (int): GOES satellite number (16 or 17)
        scan_mode (int): ABI scan mode (3 or 6)

    Returns:
        tuple[xr.DataArray, np.ndarray, np.ndarray]: the cropped channel, and
        its 2D longitude and latitude grids

    Raises:
        ValueError: if no files are found on S3 for this time and channel
    """
    from satpy import Scene
    from satpy.readers import FSFile
    import fsspec

    path = f"noaa-goes{goes_num}/ABI-L1b-RadF/{dt.year:04}/{dt.strftime('%j')}/{dt.hour:02}"
    filename = (
        path
        + f"/OR_ABI-L1b-RadF-M{scan_mode:01}{channel}_G{goes_num:02}_s{dt.strftime('%Y%j%H')}{dt.minute:02}*"
    )

    the_files = fsspec.open_files("simplecache::s3://" + filename, s3={"anon": True})
    fs_files = [FSFile(open_file) for open_file in the_files]
    logger.info("Found %d files for %s", len(fs_files), filename)

    if not fs_files:
        raise ValueError(f"No files found: {filename}")

    scn = Scene(filenames=fs_files, reader="abi_l1b")
    scn.load([channel])
    chan_scn = scn.get(channel)

    lon_idx, lat_idx = chan_scn.attrs["area"].get_array_indices_from_lonlat(lon, lat)

    crop_scn = chan_scn[
        lat_idx - lat_height : lat_idx + lat_height,
        lon_idx - lon_width : lon_idx + lon_width,
    ]
    crop_lon, crop_lat = crop_lonlats(crop_scn, chan_scn.attrs["area"].crs)
    return crop_scn, crop_lon, crop_lat


def get_hima_da(
    dt: datetime,
    lat: float,
    lon: float,
    channel: str,
    px_dim: int = 200,
    hima_num: int = 8,
    cache_path: str = "/tmp/himawari_cache",
) -> tuple[xr.DataArray, np.ndarray, np.ndarray]:
    """Load a cropped Himawari AHI full-disk channel from AWS S3.

    Downloads the segment files to a local cache, reads them with Satpy and
    crops them. The 0.5 km channel (B03) is coarsened to 1 km and the 2 km
    channels (B07, B14, B16) are interpolated to 1 km, so every channel
    gives a crop on the same 1 km grid. The cache folder is emptied before
    downloading and again after loading.

    Args:
        dt (datetime): datetime of the scan to retrieve
        lat (float): central latitude of the region of interest
        lon (float): central longitude of the region of interest
        channel (str): channel name: one of ``'B01'``, ``'B02'``, ``'B03'``,
            ``'B04'``, ``'B07'``, ``'B14'``, ``'B16'``
        px_dim (int): height and width of the crop in pixels
        hima_num (int): Himawari satellite number (8 or 9)
        cache_path (str): local directory for temporary file downloads;
            everything in it is deleted

    Returns:
        tuple[xr.DataArray, np.ndarray, np.ndarray]: the cropped channel, and
        its 2D longitude and latitude grids

    Raises:
        KeyError: if ``channel`` is not one of the supported channels
        ValueError: if no files are found on S3 for this time and channel
    """
    import s3fs
    import glob
    import os
    import shutil
    from satpy import Scene

    channel_dict = {
        "B01": "10",
        "B02": "10",
        "B03": "05",
        "B04": "10",
        "B07": "20",
        "B14": "20",
        "B16": "20",
    }
    ch_res = channel_dict[channel]
    path = f"noaa-himawari{hima_num}/AHI-L1b-FLDK/{dt.year:04}/{dt.month:02}/{dt.day:02}/{dt.hour:02}{dt.minute:02}"
    filenames1 = path + "/*R" + ch_res + "*"
    fs = s3fs.S3FileSystem(anon=True)

    os.makedirs(cache_path, exist_ok=True)
    # clean cache before downloading
    for f in glob.glob(os.path.join(cache_path, "*")):
        if os.path.isfile(f):
            os.remove(f)
        else:
            shutil.rmtree(f)

    logger.info("Downloading Himawari files from S3: %s", path)
    fs.get(filenames1, cache_path)
    filenames2 = glob.glob(os.path.join(cache_path, "*" + channel + "*"))
    if not filenames2:
        raise ValueError(f"No Himawari files found for {channel} at {path}")

    segments = [f.split("_S")[1][2:4] for f in filenames2]
    ch_seg = "10" if len(np.unique(segments)) > 1 else segments[0]
    filenames2 = glob.glob(
        os.path.join(cache_path, "*" + channel + "*S??" + ch_seg + "*")
    )

    if not filenames2:
        raise ValueError(f"No matching segment files for {channel} at {path}")

    scn = Scene(filenames=filenames2, reader="ahi_hsd")
    lat_height = px_dim // 2
    lon_width = px_dim // 2

    scn.load([channel])
    chan_scn = scn.get(channel)

    # clean cache after loading
    for f in glob.glob(os.path.join(cache_path, "*")):
        if os.path.isfile(f):
            os.remove(f)
        else:
            shutil.rmtree(f)

    lon_idx, lat_idx = chan_scn.attrs["area"].get_array_indices_from_lonlat(lon, lat)

    if channel == "B03":
        chan_scn = chan_scn.coarsen(x=2, y=2, boundary="trim").mean()
        crop_scn = chan_scn[
            lat_idx // 2 - lat_height : lat_idx // 2 + lat_height,
            lon_idx // 2 - lon_width : lon_idx // 2 + lon_width,
        ]
    elif channel in ("B07", "B14", "B16"):
        crop_scn = chan_scn[
            lat_idx - lat_height // 2 : lat_idx + lat_height // 2 + 1,
            lon_idx - lon_width // 2 : lon_idx + lon_width // 2 + 1,
        ]
        x_int = np.arange(crop_scn.x.values.min(), crop_scn.x.values.max(), 1000)
        y_int = np.arange(crop_scn.y.values.min(), crop_scn.y.values.max(), 1000)
        crop_scn = crop_scn.interp(x=x_int, y=y_int, method="nearest")
        crop_scn = crop_scn.reindex(y=list(reversed(crop_scn.y)))
    else:
        crop_scn = chan_scn[
            lat_idx - lat_height : lat_idx + lat_height,
            lon_idx - lon_width : lon_idx + lon_width,
        ]

    crop_lon, crop_lat = crop_lonlats(crop_scn, chan_scn.attrs["area"].crs)
    return crop_scn, crop_lon, crop_lat
