"""
Utilities to build the BigQuery table of wildfire snapshots to download.

Splits each wildfire into 1-day pieces, picks the satellite and scan mode for
each piece, lists the daytime snapshots to download, and reads and writes
the BigQuery tables that track the download status.
"""

import logging
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import pytz
from google.cloud import bigquery
from google.cloud.exceptions import NotFound
from pysolar.solar import get_altitude

loglevel = logging.INFO
logfmt = "[%(levelname)s] %(asctime)s - %(message)s"
logging.basicConfig(level=loglevel, format=logfmt)


def insert_into_dataset(
    pyroCb_id: int, piece_id: int, band: int, date_idx: int, success: str, opts: Any
) -> None:
    """Set the download status of one snapshot band in the ``fires`` table.

    The query is submitted but not waited for, so errors are not raised here.

    Args:
        pyroCb_id (int): pyroCb event id
        piece_id (int): wildfire piece id within the event
        band (int): band number
        date_idx (int): snapshot index within the piece
        success (str): new status, e.g. "success" or "fail"
        opts (Any): options object whose ``bigquery`` attribute is the
            BigQuery dataset holding the ``fires`` table
    """
    client = bigquery.Client()

    query = "UPDATE {}.fires SET status = @success WHERE piece_id > 0 AND pyroCb_id = @pyroCb_id AND piece_id = @piece_id AND band = @band AND date_idx = @date_idx ORDER BY pyroCb_id, piece_id, date_idx, band, status".format(
        opts.bigquery
    )

    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("success", "STRING", success),
            bigquery.ScalarQueryParameter("pyroCb_id", "INT64", pyroCb_id),
            bigquery.ScalarQueryParameter("piece_id", "INT64", piece_id),
            bigquery.ScalarQueryParameter("band", "INT64", band),
            bigquery.ScalarQueryParameter("date_idx", "INT64", date_idx),
        ]
    )

    query_job = client.query(query, job_config=job_config)


def create_dataset(dataset_id: str, region_name: str) -> None:
    """Create a dataset in Google BigQuery if it does not exist.

    Args:
        dataset_id (str): name of the dataset
        region_name (str): region of the data centre, e.g. europe-west2 for London
    """

    client = bigquery.Client()
    reference = client.dataset(dataset_id)

    try:
        client.get_dataset(reference)
    except NotFound:
        dataset = bigquery.Dataset(reference)
        dataset.location = region_name

        dataset = client.create_dataset(dataset)


def insert_dataset(df: pd.DataFrame, table: str) -> bigquery.LoadJob:
    """Insert data from a pandas DataFrame into Google BigQuery.

    Args:
        df (pd.DataFrame): data to insert
        table (str): BigQuery dataset and table, e.g. "competitors.products"

    Returns:
        bigquery.LoadJob: the load job (call ``.result()`` to wait for it)
    """

    client = bigquery.Client()
    return client.load_table_from_dataframe(df, table)


def delete_dataset(dataset: str) -> None:
    """Delete a BigQuery table, printing a message if it does not exist.

    Despite the name, this deletes a table (``client.delete_table``), not a
    whole dataset.

    Args:
        dataset (str): table to delete, e.g. "dataset.table"
    """
    client = bigquery.Client()
    try:
        client.delete_table(dataset)
    except NotFound:
        print("Dataset is not found.")


def getlocalmidnightutc(currtimezone: str, currdate: str) -> str:
    """Local midnight of a date, as a UTC time: where the satellite images start.

    Args:
        currtimezone (str): time zone name, e.g. "America/Anchorage"
        currdate (str): date as "YYYY-MM-DD"

    Returns:
        str: local midnight converted to UTC, e.g. "2019-06-01 08:00:00+00:00"
    """
    localtz = pytz.timezone(currtimezone)
    utcdate = currdate
    yr, mo, day = utcdate.split("-")

    loc_dt = localtz.localize(datetime(int(yr), int(mo), int(day), 0, 0, 0))
    utc = pytz.utc
    return str(loc_dt.astimezone(utc))


def getDateTimes_for_wildfire_piece(
    ini_time: datetime, size_days: float, freq: float
) -> list[datetime]:
    """Times to download over a wildfire piece, every ``freq`` minutes.

    ``ini_time`` is assumed to be on the hour (MM:SS = 00:00).

    Args:
        ini_time (datetime): start of the piece
        size_days (float): length of the piece in days
        freq (float): sampling interval in minutes

    Returns:
        list[datetime]: times from ``ini_time`` (included) to
        ``ini_time + size_days`` (excluded)
    """
    end_time = ini_time + timedelta(days=size_days)
    return [
        (ini_time + timedelta(hours=freq * i / 60))
        for i in range(int((end_time - ini_time).total_seconds() / 60.0 / freq))
    ]


def solar_zenith_angle(lon: float, lat: float, date_time: datetime) -> float:
    """Solar zenith angle at a location and time.

    Args:
        lon (float): longitude in °E
        lat (float): latitude in °N
        date_time (datetime): time in UTC; any time zone it carries is
            replaced by UTC

    Returns:
        float: solar zenith angle in degrees
    """
    dobj = date_time.replace(tzinfo=timezone.utc)
    sza = float(90) - get_altitude(lat, lon, dobj)
    return sza


def filter_daytime_dates(
    lat: float, lon: float, dates_extract: Sequence[datetime], thrs: float
) -> list[datetime]:
    """Keep the times when the sun is high enough at a location.

    Args:
        lat (float): latitude in °N
        lon (float): longitude in °E
        dates_extract (Sequence[datetime]): times in UTC
        thrs (float): maximum solar zenith angle in degrees

    Returns:
        list[datetime]: the times whose solar zenith angle is below ``thrs``
    """
    szas = [
        solar_zenith_angle(lon, lat, dates_extract[i])
        for i in range(len(dates_extract))
    ]
    (indx,) = np.where(np.array(szas) < thrs)
    return [dates_extract[i] for i in indx]


def getDatePieces(df: pd.DataFrame, i: int, size_days: float) -> list[datetime]:
    """Start times of the pieces that row ``i`` of the wildfire table splits into.

    Args:
        df (pd.DataFrame): wildfires, with ``extract_ini_date_utc`` and
            ``length_fire`` (in days) columns
        i (int): row position in ``df``
        size_days (float): length of each piece in days

    Returns:
        list[datetime]: start time of each piece, ``size_days`` apart
    """
    ini = df.iloc[i].extract_ini_date_utc
    num_pieces = int(np.ceil(df.iloc[i].length_fire / size_days))
    days_add = np.linspace(0, size_days * (num_pieces), num_pieces + 1)
    indx = np.where(days_add < df.iloc[i].length_fire)
    days_add = days_add[indx]
    date_list_ini = [ini + timedelta(days=x) for x in days_add.tolist()]
    date_list_ini

    return date_list_ini


def checkdate(
    curryear: float,
    currmonth: float,
    currday: float,
    opyear: float,
    opmonth: float,
    opday: float,
) -> bool:
    """Whether a date is on or after the date a satellite became operational.

    Args:
        curryear (float): year of the date to check
        currmonth (float): month of the date to check
        currday (float): day of the date to check
        opyear (float): year the satellite became operational
        opmonth (float): month the satellite became operational
        opday (float): day the satellite became operational

    Returns:
        bool: True if the date is on or after the operational date
    """

    if curryear > opyear:
        return True
    elif curryear == opyear:
        if currmonth > opmonth:
            return True
        elif currmonth == opmonth:
            if currday >= opday:
                return True
            else:
                return False
        else:
            return False
    else:
        return False


def checkdatetime(
    curryear: float,
    currmonth: float,
    currday: float,
    currhour: float,
    opyear: float,
    opmonth: float,
    opday: float,
    ophour: float,
) -> bool:
    """Whether a date and hour is on or after a reference date and hour.

    Args:
        curryear (float): year to check
        currmonth (float): month to check
        currday (float): day to check
        currhour (float): hour to check
        opyear (float): reference year
        opmonth (float): reference month
        opday (float): reference day
        ophour (float): reference hour

    Returns:
        bool: True if the time to check is at or after the reference
    """
    if curryear > opyear:
        return True
    elif curryear == opyear:
        if currmonth > opmonth:
            return True
        elif currmonth == opmonth:
            if currday > opday:
                return True
            elif currday == opday:
                if currhour >= ophour:
                    return True
                else:
                    return False
            else:
                return False
        else:
            return False
    else:
        return False


def getsatellite(latitude: float, longitude: float, currdate: str) -> str:
    """Pick the geostationary satellite that covers a location on a date.

    Positive longitudes use Himawari (from July 2015). Negative longitudes
    use GOES-16 east of 110°W (from 18 Dec 2017), and GOES-17 west of it
    (from 12 Feb 2019, GOES-16 before that).

    Args:
        latitude (float): latitude in °N (not used)
        longitude (float): longitude in °E
        currdate (str): date as "YYYY-MM-DD"

    Returns:
        str: "Himawari", "GOES16", "GOES17", or "NaN" if no satellite was
        operational on that date
    """
    utcdate = currdate
    yr, mo, dy = utcdate.split("-")
    year = float(yr)
    month = float(mo)
    day = float(dy)

    if longitude > 0:
        # Himawari data available from July 2015
        if checkdate(year, month, day, 2015, 7, 1):
            return "Himawari"
        else:
            return "NaN"
    else:
        # GOES-16 becomes operational Dec. 18 2017
        if longitude > -110:
            if checkdate(year, month, day, 2017, 12, 18):
                return "GOES16"
            else:
                return "NaN"

        # GOES-17 becomes operational Feb. 12 2019
        else:
            if checkdate(year, month, day, 2019, 2, 12):
                return "GOES17"
            elif checkdate(year, month, day, 2017, 12, 18):
                return "GOES16"
            else:
                return "NaN"


def getscanmode(currdatetime: datetime | str, satellite: str) -> int | None:
    """ABI scan mode of a GOES image at a given time.

    Args:
        currdatetime (datetime | str): time of the image, or a string like
            "YYYY-MM-DD HH:MM:SS"
        satellite (str): "Himawari", "GOES16" or "GOES17"

    Returns:
        int | None: None for Himawari; for GOES, 6 from 2019-04-02 16:00 UTC
        and 3 before
    """
    currdate = str(currdatetime).split()[0]
    currtime = str(currdatetime).split()[1]
    utcdate = currdate
    yr, mo, dy = utcdate.split("-")
    year = float(yr)
    month = float(mo)
    day = float(dy)
    hour = float(currtime.split(":")[0])

    if satellite == "Himawari":
        return None
    else:
        # GOES scan mode changed from 3 to 6 on 2019-04-02 16:00 UTC
        if checkdatetime(year, month, day, hour, 2019, 4, 2, 16):
            return 6
        else:
            return 3


def blowUpWildfires(wildfires: pd.DataFrame, size_days: float) -> pd.DataFrame:
    """Split each wildfire into non-overlapping pieces of ``size_days`` days.

    Args:
        wildfires (pd.DataFrame): one row per wildfire, with
            ``extract_longitude``, ``extract_latitude``, ``pyroCb_id``,
            ``extract_ini_date_utc``, ``extract_end_date_utc`` and
            ``length_fire`` (in days) columns
        size_days (float): length of each piece in days

    Returns:
        pd.DataFrame: one row per piece, with ``pyroCb_id``, ``piece_id``
        (1, 2, ... within each wildfire), ``wildfire_piece_id``
        ("<pyroCb_id>_<piece_id>"), ``longitude``, ``latitude``,
        ``extract_ini_date`` and ``satellite``
    """

    wildfire_pieces = wildfires.copy()

    # housekeeping
    wildfire_pieces = wildfire_pieces[
        [
            "extract_longitude",
            "extract_latitude",
            "pyroCb_id",
            "extract_ini_date_utc",
            "extract_end_date_utc",
        ]
    ]
    wildfire_pieces = wildfire_pieces.rename(
        columns={"extract_longitude": "longitude", "extract_latitude": "latitude"}
    )

    # blow up  into 1 day non-overlaping wildfire pieces
    wildfire_pieces["date_pieces"] = [
        getDatePieces(wildfires, i, size_days) for i in range(wildfires.shape[0])
    ]
    ids = [
        np.linspace(
            1,
            len(wildfire_pieces.iloc[i]["date_pieces"]),
            len(wildfire_pieces.iloc[i]["date_pieces"]),
            dtype=int,
        ).tolist()
        for i in range(wildfires.shape[0])
    ]
    ids = [ids[i][j] for i in range(len(ids)) for j in range(len(ids[i]))]
    wildfire_pieces = wildfire_pieces.explode("date_pieces")
    wildfire_pieces["wildfire_piece_id"] = [
        str(wildfire_pieces.iloc[i].pyroCb_id) + "_" + str(ids[i])
        for i in range(wildfire_pieces.shape[0])
    ]
    wildfire_pieces["piece_id"] = [ids[i] for i in range(wildfire_pieces.shape[0])]

    # housekeeping
    wildfire_pieces = wildfire_pieces.drop(
        columns=["extract_ini_date_utc", "extract_end_date_utc"]
    )
    wildfire_pieces = wildfire_pieces.rename(
        columns={"date_pieces": "extract_ini_date"}
    )
    wildfire_pieces = wildfire_pieces[
        [
            "pyroCb_id",
            "piece_id",
            "wildfire_piece_id",
            "longitude",
            "latitude",
            "extract_ini_date",
        ]
    ]

    # find correct satellite to query
    wildfire_pieces["satellite"] = [
        getsatellite(
            wildfire_pieces.iloc[i].latitude,
            wildfire_pieces.iloc[i].longitude,
            str(wildfire_pieces.iloc[i].extract_ini_date).split()[0],
        )
        for i in range(wildfire_pieces.shape[0])
    ]

    return wildfire_pieces


def getIndx(
    type_dates: np.ndarray, indx: np.ndarray, i: int, maxLook: int, after: int
) -> int:
    """Offset to the nearest available GOES time before or after a wanted time.

    Args:
        type_dates (np.ndarray): for each time in the sorted list of all
            times, 1 if it is an available GOES time and 2 if it is a
            wanted time
        indx (np.ndarray): positions of the wanted times in ``type_dates``
        i (int): which wanted time to look from
        maxLook (int): how many positions to look through
        after (int): 1 to look forward, -1 to look backward

    Returns:
        int: signed offset from the wanted time to the nearest available time

    Raises:
        IndexError: if no available time is found within ``maxLook`` positions
    """
    (indx2,) = np.where(
        type_dates[indx[i] + after * np.linspace(0, maxLook, maxLook + 1, dtype=int)]
        == 1
    )
    return after * indx2[0]


def getDatesKeys(
    wildfire_pieces: pd.DataFrame,
    available_goes_dates: np.ndarray,
    size_days: float,
    freq: float,
) -> np.ndarray:
    """Table matching each wanted time to the closest available GOES time.

    Covers every ``freq``-minute time from the first piece's start to the
    last piece's end.

    Args:
        wildfire_pieces (pd.DataFrame): wildfire pieces, with an
            ``extract_ini_date`` column
        available_goes_dates (np.ndarray): times of the available GOES images
        size_days (float): length of each piece in days
        freq (float): sampling interval in minutes

    Returns:
        np.ndarray: N x 2 array of (wanted time, closest available GOES time)
    """
    min_ini_date = np.min(wildfire_pieces.extract_ini_date)
    max_ini_date = np.max(wildfire_pieces.extract_ini_date) + timedelta(days=size_days)
    period_all = max_ini_date - min_ini_date
    dates_extract = getDateTimes_for_wildfire_piece(min_ini_date, period_all.days, freq)
    dates_extract = np.array(dates_extract)
    all_dates = np.hstack([available_goes_dates, dates_extract])
    type_dates = np.hstack(
        [np.ones(available_goes_dates.shape[0]), 2 * np.ones(dates_extract.shape[0])]
    )
    o = np.argsort(all_dates)
    all_dates = all_dates[o]
    type_dates = type_dates[o]
    (indx,) = np.where(type_dates == 2)
    indxBefore = np.array(
        [getIndx(type_dates, indx, i, 10, -1) for i in range(indx.shape[0])]
    )
    indxAfter = np.array(
        [getIndx(type_dates, indx, i, 10, 1) for i in range(indx.shape[0])]
    )
    dateBefore = all_dates[indx + indxBefore]
    dateAfter = all_dates[indx + indxAfter]
    distBefore = dates_extract - dateBefore
    distBefore = np.array(
        [distBefore[i].total_seconds() for i in range(distBefore.shape[0])]
    )
    distAfter = dateAfter - dates_extract
    distAfter = np.array(
        [distAfter[i].total_seconds() for i in range(distAfter.shape[0])]
    )
    dists = np.vstack([distBefore, distAfter]).T
    indx2 = np.vstack([indxBefore, indxAfter]).T
    indxWhich = np.apply_along_axis(np.argmin, 1, dists)
    indx3 = np.array([indx2[i, indxWhich[i]] for i in range(indxWhich.shape[0])])
    closestGoesDate = all_dates[indx + indx3]
    dates_keys = np.vstack([dates_extract, closestGoesDate]).T
    return dates_keys


def findDateKey(dates_extract: np.ndarray, dates_keys: np.ndarray, j: int) -> int:
    """Row of ``dates_keys`` whose wanted time is ``dates_extract[j]``.

    Args:
        dates_extract (np.ndarray): wanted times
        dates_keys (np.ndarray): table from ``getDatesKeys``
        j (int): which wanted time to look up

    Returns:
        int: row index in ``dates_keys``
    """
    (indx,) = np.where(dates_extract[j] == dates_keys[:, 0])
    return indx[0]


def getDates(
    wildfire_pieces: pd.DataFrame,
    i: int,
    size_days: float,
    freq: float,
    sza_thrs: float,
    dates_keys: np.ndarray,
) -> np.ndarray | None:
    """Daytime snapshot times to download for one wildfire piece.

    Lists the times every ``freq`` minutes over the piece, keeps those with
    a solar zenith angle below ``sza_thrs``, and for GOES pieces replaces
    each with the closest available GOES time.

    Args:
        wildfire_pieces (pd.DataFrame): wildfire pieces, with
            ``extract_ini_date``, ``latitude``, ``longitude`` and
            ``satellite`` columns
        i (int): row position of the piece
        size_days (float): length of each piece in days
        freq (float): sampling interval in minutes
        sza_thrs (float): maximum solar zenith angle in degrees
        dates_keys (np.ndarray): table from ``getDatesKeys``

    Returns:
        np.ndarray | None: snapshot times, or None for a GOES piece with no
        daytime times
    """
    if i % 300 == 0:
        logging.info("i: " + str(i))
    dates_extract = getDateTimes_for_wildfire_piece(
        wildfire_pieces.iloc[i].extract_ini_date, size_days, freq
    )
    dates_extract = filter_daytime_dates(
        wildfire_pieces.iloc[i].latitude,
        wildfire_pieces.iloc[i].longitude,
        dates_extract,
        sza_thrs,
    )
    dates_extract = np.array(dates_extract)
    # print(dates_extract.shape)

    if wildfire_pieces.iloc[i].satellite != "Himawari":
        indx = np.array(
            [
                findDateKey(dates_extract, dates_keys, j)
                for j in range(dates_extract.shape[0])
            ]
        )
        # print(indx.shape)
        if indx.shape[0] == 0:
            dates_extract = None
        else:
            dates_extract = dates_keys[indx, 1]

    return dates_extract


def blowUpWildfirePieces(
    wildfire_pieces: pd.DataFrame,
    bands: dict[str, list[int]],
    sza_thrs: float,
    size_days: float,
    freq: float,
    available_goes_dates: np.ndarray,
) -> pd.DataFrame:
    """Split each wildfire piece into one row per snapshot time and band.

    Pieces with no daytime snapshot are dropped. Each row gets a
    ``status`` of "pending", or "outofview" for the Alaska fires that the
    satellites cannot see.

    Args:
        wildfire_pieces (pd.DataFrame): output of ``blowUpWildfires``
        bands (dict[str, list[int]]): bands to download for each satellite
        sza_thrs (float): maximum solar zenith angle in degrees
        size_days (float): length of each piece in days
        freq (float): sampling interval in minutes
        available_goes_dates (np.ndarray): times of the available GOES images

    Returns:
        pd.DataFrame: one row per piece, snapshot and band, with the piece
        columns plus ``snapshot``, ``date_idx``, ``scanmode``, ``status``
        and ``band``
    """

    dates_keys = getDatesKeys(wildfire_pieces, available_goes_dates, size_days, freq)

    # blow up by snapshots
    wildfire_snapshots = wildfire_pieces.copy()
    wildfire_snapshots["snapshot"] = [
        getDates(wildfire_pieces, i, size_days, freq, sza_thrs, dates_keys)
        for i in range(wildfire_pieces.shape[0])
    ]

    # delete pieces with no available dates
    idx = [
        np.all(np.logical_not(pd.isnull(wildfire_snapshots.iloc[i].snapshot)))
        for i in range(wildfire_snapshots.shape[0])
    ]
    (idx,) = np.where(idx)
    print("keep: ", idx.shape[0], " out of: ", wildfire_pieces.shape[0])
    wildfire_snapshots = wildfire_snapshots.iloc[idx]

    date_idx = [
        np.linspace(
            1,
            len(wildfire_snapshots.iloc[i]["snapshot"]),
            len(wildfire_snapshots.iloc[i]["snapshot"]),
            dtype=int,
        ).tolist()
        for i in range(wildfire_snapshots.shape[0])
    ]
    date_idx = [
        date_idx[i][j] for i in range(len(date_idx)) for j in range(len(date_idx[i]))
    ]

    wildfire_snapshots = wildfire_snapshots.explode("snapshot")
    wildfire_snapshots["date_idx"] = date_idx

    # find correct scanmode
    wildfire_snapshots["scanmode"] = [
        getscanmode(
            wildfire_snapshots.iloc[i].extract_ini_date,
            wildfire_snapshots.iloc[i].satellite,
        )
        for i in range(wildfire_snapshots.shape[0])
    ]

    # bands = [b+1 for b in range(num_bands)]

    # download status pending/success/fail
    wildfire_snapshots["status"] = "pending"
    alaska_locations_outofview = [258, 259, 260, 265, 266]
    wildfire_snapshots.loc[
        wildfire_snapshots.pyroCb_id.isin(alaska_locations_outofview), "status"
    ] = "outofview"

    # blow up by bands
    wildfire_snapshots["band"] = [
        bands[wildfire_snapshots.iloc[i].satellite]
        for i in range(wildfire_snapshots.shape[0])
    ]
    wildfire_snapshots = wildfire_snapshots.explode("band")

    # housekeeping
    wildfire_snapshots = wildfire_snapshots.drop(columns="extract_ini_date")

    return wildfire_snapshots
