"""
Download ERA5 data from the Copernicus Climate Data Store (CDS) and copy it
to the Google Cloud Storage bucket.

This script requires the CDS API:
 1. Install the python library with 'pip install cdsapi'
 2. Register on the Copernicus Climate Data Store
 3. Set up the API key following the instructions on the website
"""

import cdsapi
from os import system

# Setup client
c = cdsapi.Client()


# Spatio-temporal variables

years = ["2019"]

months = ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12"]

days = [
    "01",
    "02",
    "03",
    "04",
    "05",
    "06",
    "07",
    "08",
    "09",
    "10",
    "11",
    "12",
    "13",
    "14",
    "15",
    "16",
    "17",
    "18",
    "19",
    "20",
    "21",
    "22",
    "23",
    "24",
    "25",
    "26",
    "27",
    "28",
    "29",
    "30",
    "31",
]

times = [
    "00:00",
    "01:00",
    "02:00",
    "03:00",
    "04:00",
    "05:00",
    "06:00",
    "07:00",
    "08:00",
    "09:00",
    "10:00",
    "11:00",
    "12:00",
    "13:00",
    "14:00",
    "15:00",
    "16:00",
    "17:00",
    "18:00",
    "19:00",
    "20:00",
    "21:00",
    "22:00",
    "23:00",
]

areas = [
    "north_america",
]  # 'australia']
area_dict = {"north_america": [70, -170, 25, -50], "australia": [-10, 110, -45, 155]}


# Pressure variables

pressure_variables = [
    "relative_humidity",
    "vertical_velocity",
    "u_component_of_wind",
    "v_component_of_wind",
]

pressure_dict = {
    "relative_humidity": ["650", "750", "850"],
    "u_component_of_wind": "250",
    "v_component_of_wind": "250",
    "vertical_velocity": "1",
}


# Single level variables

single_lvl_variables = [
    "convective_inhibition",
    "geopotential",
    "surface_latent_heat_flux",
    "surface_sensible_heat_flux",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "10m_wind_gust_since_previous_post_processing",
    "boundary_layer_height",
    "convective_available_potential_energy",
]


# Fuel variables
fuel_variables = [
    "high_vegetation_cover",
    "low_vegetation_cover",
    "type_of_high_vegetation",
    "type_of_low_vegetation",
]


def download_pressure_variables(
    years: list[str],
    months: list[str],
    days: list[str],
    times: list[str],
    areas: list[str],
    area_dict: dict[str, list[float]],
    pressure_variables: list[str],
    pressure_dict: dict[str, str | list[str]],
) -> None:
    """Download ERA5 pressure-level variables and copy them to the GCS bucket.

    One file per year, variable and area, named ``<variable>_<year>.nc``, is
    copied to ``gs://eu-aerosols-landing/ERA5/raw_data/<area>/`` and then
    deleted locally.

    Args:
        years (list[str]): years to download, e.g. ``["2019"]``
        months (list[str]): months to download, e.g. ``["01", "02"]``
        days (list[str]): days of the month to download, e.g. ``["01", "02"]``
        times (list[str]): hours to download, e.g. ``["00:00", "01:00"]``
        areas (list[str]): names of the areas to download; keys of ``area_dict``
        area_dict (dict[str, list[float]]): extent of each area as
            ``[north, west, south, east]`` in degrees
        pressure_variables (list[str]): pressure-level variables to download
        pressure_dict (dict[str, str | list[str]]): pressure level(s) in hPa
            to download for each variable
    """

    for y in years:
        for v in pressure_variables:
            for a in areas:
                filename = v + "_" + y + ".nc"

                c.retrieve(
                    "reanalysis-era5-pressure-levels",
                    {
                        "product_type": "reanalysis",
                        "format": "netcdf",
                        "variable": v,
                        "pressure_level": pressure_dict[v],
                        "year": y,
                        "month": months,
                        "day": days,
                        "time": times,
                        "area": area_dict[a],
                    },
                    filename,
                )

                move_command = (
                    "gsutil cp "
                    + filename
                    + " gs://eu-aerosols-landing/ERA5/raw_data/"
                    + a
                    + "/"
                )
                system(move_command)

                # delete file once it's been copied
                del_command = "rm " + filename
                system(del_command)


def download_single_lvl_variables(
    years: list[str],
    months: list[str],
    days: list[str],
    times: list[str],
    areas: list[str],
    area_dict: dict[str, list[float]],
    single_lvl_variables: list[str],
) -> None:
    """Download ERA5 single-level variables and copy them to the GCS bucket.

    One file per year, variable and area, named ``<variable>_<year>.nc``, is
    copied to ``gs://eu-aerosols-landing/ERA5/raw_data/<area>/`` and then
    deleted locally.

    Args:
        years (list[str]): years to download, e.g. ``["2019"]``
        months (list[str]): months to download, e.g. ``["01", "02"]``
        days (list[str]): days of the month to download, e.g. ``["01", "02"]``
        times (list[str]): hours to download, e.g. ``["00:00", "01:00"]``
        areas (list[str]): names of the areas to download; keys of ``area_dict``
        area_dict (dict[str, list[float]]): extent of each area as
            ``[north, west, south, east]`` in degrees
        single_lvl_variables (list[str]): single-level variables to download
    """
    for y in years:
        for v in single_lvl_variables:
            for a in areas:

                filename = v + "_" + y + ".nc"

                c.retrieve(
                    "reanalysis-era5-single-levels",
                    {
                        "product_type": "reanalysis",
                        "format": "netcdf",
                        "variable": v,
                        "year": y,
                        "month": months,
                        "day": days,
                        "time": times,
                        "area": area_dict[a],
                    },
                    filename,
                )

                move_command = (
                    "gsutil cp "
                    + filename
                    + " gs://eu-aerosols-landing/ERA5/raw_data/"
                    + a
                    + "/"
                )
                system(move_command)

                # delete file once it's been copied
                del_command = "rm " + filename
                system(del_command)


def download_fuel_variables(
    years: list[str],
    months: list[str],
    days: list[str],
    times: list[str],
    areas: list[str],
    area_dict: dict[str, list[float]],
    fuel_variables: list[str],
) -> None:
    """Download the ERA5 vegetation (fuel) variables and copy them to the GCS bucket.

    All fuel variables go into one file per year and area, named
    ``fuel_<year>.nc``, which is copied to
    ``gs://eu-aerosols-landing/ERA5/raw_data/<area>/`` and then deleted locally.

    Args:
        years (list[str]): years to download, e.g. ``["2019"]``
        months (list[str]): months to download, e.g. ``["01", "02"]``
        days (list[str]): days of the month to download, e.g. ``["01", "02"]``
        times (list[str]): hours to download, e.g. ``["00:00", "01:00"]``
        areas (list[str]): names of the areas to download; keys of ``area_dict``
        area_dict (dict[str, list[float]]): extent of each area as
            ``[north, west, south, east]`` in degrees
        fuel_variables (list[str]): vegetation variables to download
    """
    for y in years:
        for a in areas:

            filename = "fuel_" + y + ".nc"

            c.retrieve(
                "reanalysis-era5-single-levels",
                {
                    "product_type": "reanalysis",
                    "format": "netcdf",
                    "variable": fuel_variables,
                    "year": y,
                    "month": months,
                    "day": days,
                    "time": times,
                    "area": area_dict[a],
                },
                filename,
            )

            move_command = (
                "gsutil cp "
                + filename
                + " gs://eu-aerosols-landing/ERA5/raw_data/"
                + a
                + "/"
            )
            system(move_command)

            # delete file once it's been copied
            del_command = "rm " + filename
            system(del_command)
