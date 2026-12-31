# Once the raw ERA5 data is downloaded:
# 1. Prepare the bucket with the zarr file by running 'era5_prep_bucket.py'
# 2. Run the loop to crop, reproject and save the data


import os
from collections.abc import Callable, MutableMapping
from datetime import datetime, timedelta

import numpy as np
import xarray as xr
import zarr
from gcsfs import GCSFileSystem
from google.cloud import bigquery, storage
from tqdm import tqdm

# ERA5 variables to crop for each event
VARIABLE_LIST = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "10m_wind_gust_since_previous_post_processing",
    "boundary_layer_height",
    "convective_available_potential_energy",
    "convective_inhibition",
    "geopotential",
    "surface_latent_heat_flux",
    "surface_sensible_heat_flux",
    "relative_humidity",
    "vertical_velocity",
    "u_component_of_wind",
    "v_component_of_wind",
    "fuel",
]


def load_era5_files(time: datetime, lon: np.ndarray, variable: str) -> xr.Dataset:
    """Load the ERA5 data for one variable over the 24 hours from the event time.

    Downloads the yearly ERA5 file from GCS into ``data/<region>/`` if it is not
    already there.

    Args:
        time (datetime): wildfire event datetime
        lon (np.ndarray): 2D longitude grid of the event patch; its sign picks
            the region (positive: Australia, negative: North America)
        variable (str): variable to load

    Returns:
        xr.Dataset: the variable from ``time`` to ``time + 23h``
    """

    year = str(time.year)

    if lon[0, 0] > 0:
        a = "australia"
    elif lon[0, 0] < 0:
        a = "north_america"
    else:
        raise ValueError("Cannot pick a region for longitude 0")

    filename = variable + "_" + year + ".nc"

    if not os.path.exists("data/" + a + "/" + filename):
        raw_dir = "gs://eu-aerosols-landing/ERA5/raw_data/"
        raw_filepath = raw_dir + a + "/" + filename
        print("downloading: ", raw_filepath)
        dl_command = "gsutil -m cp " + raw_filepath + " data/" + a + "/" + filename
        os.system(dl_command)

    t_end = time + timedelta(hours=23)
    da1 = xr.open_dataset("data/" + a + "/" + filename)
    da2 = da1.sel(time=slice(time, t_end))
    return da2


def save_zarr(
    fs_mapper: Callable[[str], MutableMapping],
    event_id: str,
    arr: np.ndarray,
    storage_path: str,
) -> None:
    """Write an event's ERA5 data into the zarr array prepared by era5_prep_bucket.py.

    Args:
        fs_mapper (Callable[[str], MutableMapping]): maps a path to a zarr
            store, e.g. ``GCSFileSystem.get_mapper``
        event_id (str): wildfire piece id
        arr (np.ndarray): data with shape (timesteps, bands, x, y)
        storage_path (str): root path of the zarr archive
    """
    data_path = os.path.join(storage_path, event_id, "data")
    empty_arr = zarr.open_array(
        store=fs_mapper(data_path),
        dtype=np.float32,
    )
    empty_arr[:, :, :, :] = arr


def create_query() -> str:
    """Build the BigQuery query that lists the wildfire pieces.

    Returns:
        str: SQL selecting the rows of ``eu-aerosols.pyrocb.fires`` with
        ``piece_id > 0``, sorted by pyroCb id, piece id, date index, band
        and status
    """
    query = """
    SELECT
        pyrocb_id,
        piece_id,
        wildfire_piece_id,
        longitude,
        latitude,
        snapshot,
        date_idx,
        band, 
        satellite,
        scanmode,
        status,
        job_group
    FROM
        `eu-aerosols.pyrocb.fires`
             """

    clause = "WHERE piece_id > 0"

    sort_clause = """
        ORDER BY 
            pyroCb_id, 
            piece_id, 
            date_idx,
            band,
            status
                  """

    return query + clause + sort_clause


def main() -> list[str]:
    """Crop and reproject ERA5 onto each wildfire piece's patch and save it.

    Events whose output already exists in the bucket are skipped.

    Returns:
        list[str]: ids of the events that failed
    """
    # Define directories to load and save data
    fs = GCSFileSystem()
    bucket = "eu-aerosols-landing"
    indir = "WildFireSubevents"  # 'WildFireDataFlow'
    download_root = "gs://{}/{}/".format(bucket, indir)
    output_dir = "ERA5/crop_data"
    storage_path = "gs://{}/{}/".format(bucket, output_dir)

    # Create event list
    bqclient = bigquery.Client()
    event_df = (
        bqclient.query(create_query())
        .result()
        .to_dataframe(
            # Optionally, explicitly request to use the BigQuery Storage API. As of
            # google-cloud-bigquery version 1.26.0 and above, the BigQuery Storage
            # API is used by default.
            create_bqstorage_client=True,
        )
    )

    # Only keep wildfire events that were successfully downloaded
    event_df2 = event_df[event_df["status"] == "success"].drop_duplicates(
        "wildfire_piece_id"
    )

    # Make event lists
    event_list = event_df2["wildfire_piece_id"].values.tolist()
    date_list = event_df2["snapshot"].tolist()

    storage_client = storage.Client()
    bucket_dir = storage_client.bucket(bucket)

    # Loop over events
    fail_list = []

    for event_id, snapshot in tqdm(zip(event_list, date_list), total=len(event_list)):

        # skip if cropped ERA5 file already exists
        name = os.path.join(output_dir, event_id, "data/0.0.0.0")
        if storage.Blob(bucket=bucket_dir, name=name).exists(storage_client):
            continue

        try:
            # load zarray file
            data_path = os.path.join(download_root, event_id, "data")
            za = zarr.load(fs.get_mapper(data_path))

            # check which hours indices have lat, lon info
            lat = None
            lon = None
            for hour in range(24):
                if np.any(za[hour, 19] != 0):
                    lat = za[hour, 19]
                if np.any(za[hour, 18] != 0):
                    lon = za[hour, 18]

            if lat is None or lon is None:
                print(f"{event_id}: no lat/lon found, skipping")
                fail_list.append(event_id)
                continue

            # create empty template
            proj_da = xr.DataArray(
                np.ones_like(lon),
                coords=dict(longitude=(("x", "y"), lon), latitude=(("x", "y"), lat)),
                dims=("x", "y"),
            )

            date = datetime.strptime(str(snapshot)[:13], "%Y-%m-%d %H")

            var_ds_list = []
            for v in VARIABLE_LIST:
                # load era5 data
                era5_ds = load_era5_files(date, lon, v)

                # interpolate
                reproj_ds = era5_ds.interp(
                    latitude=proj_da.latitude,
                    longitude=proj_da.longitude,
                    method="linear",
                )
                var_ds_list.append(reproj_ds)

            # merge images and split the relative humidity values over pressure levels
            big_ds = xr.merge(var_ds_list)
            big_ds = big_ds.assign(
                r650=big_ds.r.sel(level=650),
                r750=big_ds.r.sel(level=750),
                r850=big_ds.r.sel(level=850),
            )
            big_ds = big_ds.drop_vars(["r", "level"])

            # to zarr
            arr = big_ds.to_array().values
            arr = arr.transpose((1, 0, 2, 3))

            # save zarr on GCP
            save_zarr(fs.get_mapper, event_id, arr, storage_path)

        except Exception as e:
            print(f"{event_id}: error: {e!r}")
            fail_list.append(event_id)

    print(f"{len(fail_list)} events failed: {fail_list}")
    return fail_list


if __name__ == "__main__":
    main()
