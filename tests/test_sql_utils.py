"""Tests for pyrocast.utils.sql_utils — pure functions only (no BigQuery)."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from pyrocast.utils.sql_utils import (
    blowUpWildfirePieces,
    checkdate,
    checkdatetime,
    filter_daytime_dates,
    getsatellite,
    getscanmode,
    solar_zenith_angle,
)

# Canberra, Australia (UTC+11 in December)
CANBERRA_LAT, CANBERRA_LON = -35.0, 149.0


class TestCheckdate:
    def test_future_year(self):
        assert checkdate(2020, 1, 1, 2019, 12, 31) is True

    def test_past_year(self):
        assert checkdate(2018, 1, 1, 2019, 1, 1) is False

    def test_same_date(self):
        assert checkdate(2019, 6, 15, 2019, 6, 15) is True

    def test_same_year_earlier_month(self):
        assert checkdate(2019, 3, 1, 2019, 6, 1) is False


class TestCheckdatetime:
    def test_future_year(self):
        assert checkdatetime(2020, 1, 1, 0, 2019, 12, 31, 23) is True

    def test_same_day_future_hour(self):
        assert checkdatetime(2019, 4, 2, 18, 2019, 4, 2, 16) is True

    def test_same_day_past_hour(self):
        assert checkdatetime(2019, 4, 2, 10, 2019, 4, 2, 16) is False

    def test_past_day(self):
        assert checkdatetime(2019, 4, 1, 23, 2019, 4, 2, 0) is False

    def test_future_day(self):
        assert checkdatetime(2019, 4, 3, 0, 2019, 4, 2, 16) is True


class TestGetsatellite:
    def test_himawari(self):
        assert getsatellite(-33.0, 151.0, "2020-01-01") == "Himawari"

    def test_goes16_east(self):
        assert getsatellite(40.0, -80.0, "2020-01-01") == "GOES16"

    def test_goes17_west(self):
        assert getsatellite(40.0, -120.0, "2020-01-01") == "GOES17"

    def test_goes16_fallback_for_west_before_goes17(self):
        assert getsatellite(40.0, -120.0, "2018-06-01") == "GOES16"

    def test_nan_before_any_satellite(self):
        assert getsatellite(-33.0, 151.0, "2014-01-01") == "NaN"


class TestGetscanmode:
    def test_himawari_returns_none(self):
        from datetime import datetime

        assert getscanmode(datetime(2020, 1, 1, 12), "Himawari") is None

    def test_goes_mode6_after_cutover(self):
        from datetime import datetime

        assert getscanmode(datetime(2020, 1, 1, 12), "GOES16") == 6

    def test_goes_mode3_before_cutover(self):
        from datetime import datetime

        assert getscanmode(datetime(2018, 1, 1, 12), "GOES16") == 3


class TestSolarZenithAngle:
    def test_high_sun_at_local_midday(self):
        # 02:00 UTC is 13:00 local time in Canberra in summer
        sza = solar_zenith_angle(CANBERRA_LON, CANBERRA_LAT, datetime(2019, 12, 31, 2))
        assert sza == pytest.approx(12.0, abs=1.0)

    def test_sun_below_horizon_at_local_midnight(self):
        # 13:00 UTC is 00:00 local time in Canberra in summer
        sza = solar_zenith_angle(CANBERRA_LON, CANBERRA_LAT, datetime(2019, 12, 31, 13))
        assert sza > 90.0


class TestFilterDaytimeDates:
    def test_keeps_local_daytime_hours(self):
        # Swapping lat and lon gives a different set of hours, so this checks
        # that the coordinates reach solar_zenith_angle the right way round.
        hours = [datetime(2019, 12, 31, h) for h in range(24)]
        kept = filter_daytime_dates(CANBERRA_LAT, CANBERRA_LON, hours, 80.0)
        assert [d.hour for d in kept] == [0, 1, 2, 3, 4, 5, 6, 7, 8, 20, 21, 22, 23]

    def test_empty_input(self):
        assert filter_daytime_dates(CANBERRA_LAT, CANBERRA_LON, [], 80.0) == []


class TestBlowUpWildfirePieces:
    BANDS = {"Himawari": [1, 2], "GOES17": [1, 2, 3]}

    @pytest.fixture
    def snapshots(self):
        pieces = pd.DataFrame(
            {
                "pyroCb_id": [1, 258],  # 258 is one of the Alaska out-of-view fires
                "piece_id": [1, 1],
                "wildfire_piece_id": ["1_1", "258_1"],
                "longitude": [CANBERRA_LON, -150.0],
                "latitude": [CANBERRA_LAT, 64.0],
                "extract_ini_date": [datetime(2019, 12, 31), datetime(2019, 7, 1)],
                "satellite": ["Himawari", "GOES17"],
            }
        )
        # GOES images every 10 minutes from 30 June 2019 to mid-January 2020
        start = datetime(2019, 6, 30)
        goes_dates = np.array(
            [start + timedelta(minutes=10 * k) for k in range(6 * 24 * 200)]
        )
        return blowUpWildfirePieces(
            pieces,
            self.BANDS,
            sza_thrs=80.0,
            size_days=1,
            freq=60,
            available_goes_dates=goes_dates,
        )

    def test_status_marks_alaska_fires_out_of_view(self, snapshots):
        status = snapshots.groupby("pyroCb_id").status.unique()
        assert list(status[1]) == ["pending"]
        assert list(status[258]) == ["outofview"]

    def test_one_row_per_daytime_snapshot_and_band(self, snapshots):
        canberra = snapshots[snapshots.pyroCb_id == 1]
        # 13 daytime hours (see TestFilterDaytimeDates) x 2 Himawari bands
        assert len(canberra) == 13 * 2
        assert sorted(canberra.band.unique()) == [1, 2]
        assert canberra.date_idx.max() == 13

    def test_goes_bands_and_scanmode(self, snapshots):
        alaska = snapshots[snapshots.pyroCb_id == 258]
        assert sorted(alaska.band.unique()) == [1, 2, 3]
        assert set(alaska.scanmode) == {6}
