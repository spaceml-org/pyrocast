# Once the raw ERA5 data is downloaded (era5_loader.py):
# 1. Prepare the bucket with the zarr file by running this script
# 2. Run the loop to crop, reproject and save the data in 'era5_processing.py'

import contextlib
import os
import pickle
from collections.abc import Callable, Iterator, MutableMapping, Sequence

import fsspec
import joblib
import numpy as np
import zarr
from gcsfs import GCSFileSystem
from joblib import Parallel, delayed
import pandas as pd
from tqdm import tqdm

from pyrocast.utils.sql_utils import blowUpWildfires


def prepare_zarr(
    bucket: str,
    outdir: str,
    df: pd.DataFrame,
    num_days: int,
    num_bands: int,
    freq_smpl: int,
) -> None:
    """Create an empty zarr array in the bucket for each wildfire piece.

    Args:
        bucket (str): name of the GCS bucket
        outdir (str): folder in the bucket to create the archive in
        df (pd.DataFrame): wildfire pieces, with a ``wildfire_piece_id`` column
        num_days (int): number of days covered by each wildfire piece
        num_bands (int): number of bands (variables) to store per timestep
        freq_smpl (int): sampling interval in minutes
    """
    wildfirepieces = df["wildfire_piece_id"]
    event_ids = wildfirepieces.values.tolist()
    OUTPUT_DIR = "gs://{}/{}/".format(bucket, outdir)

    gcp_prepare_archive(
        event_ids,
        OUTPUT_DIR,
        n_jobs=-1,
        verbose=0,
        patch_size=200,
        timesteps=int((60 / freq_smpl) * 24 * num_days),
        bands=num_bands,
    )


@contextlib.contextmanager
def tqdm_joblib(tqdm_object: tqdm) -> Iterator[tqdm]:
    """Patch joblib so that it reports progress to the given tqdm progress bar.

    joblib's batch completion callback is restored, and the progress bar
    closed, on exit.

    Args:
        tqdm_object (tqdm): progress bar to update as joblib batches complete

    Yields:
        tqdm: the same progress bar
    """

    class TqdmBatchCompletionCallback(joblib.parallel.BatchCompletionCallBack):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)

        def __call__(self, *args, **kwargs):
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)

    old_batch_callback = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback
    try:
        yield tqdm_object
    finally:
        joblib.parallel.BatchCompletionCallBack = old_batch_callback
        tqdm_object.close()


def create_zarr_structure(
    fs_mapper: Callable[[str], MutableMapping],
    storage_root: str,
    event_id: str,
    timesteps: int = 12 * 24 * 2,
    patch_size: int = 200,
    bands: int = 6,
) -> None:
    """Create an empty float32 zarr array for one wildfire event.

    The array is written to ``<storage_root>/<event_id>/data`` with shape
    ``(timesteps, bands, patch_size, patch_size)`` and one chunk per
    timestep and band. Any existing array at that path is overwritten.

    Args:
        fs_mapper (Callable[[str], MutableMapping]): maps a path to a zarr
            store, e.g. ``GCSFileSystem.get_mapper``
        storage_root (str): root path of the zarr archive
        event_id (str): wildfire piece id
        timesteps (int): number of timesteps each event will contain
        patch_size (int): image size in pixels (assumed square)
        bands (int): number of bands to store
    """
    data_path = os.path.join(storage_root, event_id, "data")

    zarr.open_array(
        fs_mapper(data_path),
        mode="w",
        shape=(timesteps, bands, patch_size, patch_size),
        chunks=(1, 1, patch_size, patch_size),
        dtype=np.float32,
    )


def gcp_prepare_archive(
    event_ids: Sequence[str],
    storage_root: str,
    n_jobs: int = -1,
    verbose: int = 0,
    patch_size: int = 200,
    timesteps: int = 12 * 24 * 2,
    bands: int = 20,
    **kwargs,
) -> bool:
    """Build the zarr archive on GCS: one empty array per wildfire event.

    Args:
        event_ids (Sequence[str]): wildfire piece ids, one array each
        storage_root (str): GCS path of the archive, e.g. ``gs://bucket/dir/``
        n_jobs (int): number of joblib threads; -1 uses all CPUs
        verbose (int): joblib verbosity
        patch_size (int): image size in pixels (assumed square)
        timesteps (int): number of timesteps each event will contain
        bands (int): number of bands to store
        **kwargs: ignored

    Returns:
        bool: True once all arrays are created
    """
    fs = GCSFileSystem()

    # Create a zarr group at each event's root, so that a single wildfire event
    # can be opened with zarr.open(<storage_root>/<event_id>) and its "data"
    # array found inside it.
    print(len(event_ids))
    with tqdm_joblib(
        tqdm(
            desc=f"parallel building zarr tile roots on {storage_root}",
            total=len(event_ids),
        )
    ):
        Parallel(n_jobs=n_jobs, verbose=verbose, prefer="threads")(
            [
                delayed(zarr.open)(
                    fs.get_mapper(os.path.join(storage_root, event_id)), mode="a"
                )
                for event_id in event_ids
            ],
        )

    # logger.info(f"parallel building zarr archives on {storage_root}")
    jobs = []
    for event_id in event_ids:
        jobs.append(
            delayed(create_zarr_structure)(
                fs.get_mapper,
                storage_root,
                event_id,
                timesteps=timesteps,
                patch_size=patch_size,
                bands=bands,
            ),
        )

    with tqdm_joblib(
        tqdm(desc="Building Archives.", total=len(event_ids)),
    ):
        Parallel(n_jobs=n_jobs, verbose=verbose, prefer="threads")(jobs)

    return True


if __name__ == "__main__":

    fs = fsspec.filesystem("gs")
    with fs.open(
        "eu-aerosols-dev-features/wildfires_to_extract/wildfires.pkl", "rb"
    ) as f:
        wildfires = pickle.load(f)

    # transform into a wildfire piece dataframe with one chunk of time (1 day), location
    num_days = 1  # size of pieces
    wildfire_pieces = blowUpWildfires(wildfires, num_days)
    print("number of wildfire pieces: ", wildfire_pieces.shape)

    num_bands = 19
    freq_smpl = 60  # units in minutes

    bucket = "eu-aerosols-landing"
    outdir = "ERA5/crop_data2"

    prepare_zarr(bucket, outdir, wildfire_pieces, num_days, num_bands, freq_smpl)
