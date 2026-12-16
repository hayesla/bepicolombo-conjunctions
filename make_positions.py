import astropy.units as u
import numpy as np
import pandas as pd
import spiceypy
from astropy.coordinates import CartesianRepresentation
from sunpy.coordinates import HeliocentricInertial, HeliographicStonyhurst, spice
from sunpy.data import cache
from sunpy.time import parse_time

from kernels import MIO_KERNEL, load_kernels

"""
This runs and then saves the orbit numbers in a parquet file for app.
positions.parquet : heliographic position of every body, hourly
mio.parquet       : Mio's position around Mercury, every 10 minutes
"""

## We can change these for longer times etc.
START = pd.Timestamp("2027-07-03")
STOP = pd.Timestamp("2027-12-26")
PADDING = pd.Timedelta("14D")  # room for solar wind travel time
MERCURY_RADIUS = 2439.7 * u.km


BODIES = {
    "BepiColombo": "MERCURY",
    "Venus": "VENUS",
    "Earth": "EARTH",
    "Mars": "MARS BARYCENTER",
    "PSP": "PARKER SOLAR PROBE",
    "Solar Orbiter": "SOLAR ORBITER",
    "STEREO-A": "STEREO AHEAD",
}


def heliospheric_positions(dates):
    """Position of every body in two sunpy frames."""
    times = parse_time(dates)
    tables = []
    for name, spice_name in BODIES.items():
        position = spice.get_body(spice_name, times)
        stonyhurst = position.transform_to(HeliographicStonyhurst(obstime=times))
        inertial = position.transform_to(HeliocentricInertial(obstime=times))
        tables.append(pd.DataFrame({
            "time": dates,
            "body": name,
            "lon": stonyhurst.lon.to_value(u.deg),          # relative to Earth, for plotting
            "lon_inertial": inertial.lon.to_value(u.deg),   # relative to the stars, for alignments
            "lat": stonyhurst.lat.to_value(u.deg),
            "r": stonyhurst.radius.to_value(u.AU),
        }))
    return pd.concat(tables, ignore_index=True)


def mio_around_mercury(dates):
    """Mio in Mercury Solar Orbital axes, in Mercury radii.

    x points to the Sun, z along Mercury's orbit normal, y completes the set (ESA's BC_MSO frame).
    Also saves Mercury's speed across the Sun-Mercury line, in km/s, which tilts the bow shock.
    """
    times = parse_time(dates)
    mio = spice.get_body("MMO", times, spice_frame="BC_MSO").cartesian

    from_sun = spice.get_body("MERCURY", times).cartesian - spice.get_body("SUN", times).cartesian
    time_step = (times[1] - times[0]).to(u.s)
    velocity = CartesianRepresentation(np.gradient(from_sun.xyz, time_step, axis=1))
    # The cross product keeps only the part of the velocity at right angles to the Sun-Mercury line
    mercury_speed = from_sun.cross(velocity).norm() / from_sun.norm()

    return pd.DataFrame({
        "time": dates,
        "x": (mio.x / MERCURY_RADIUS).to_value(u.one),
        "y": (mio.y / MERCURY_RADIUS).to_value(u.one),
        "z": (mio.z / MERCURY_RADIUS).to_value(u.one),
        "mercury_speed": mercury_speed.to_value(u.km / u.s),
    })


def last_date_in_kernel(url, spice_name):
    """Final date a trajectory kernel covers."""
    coverage = spiceypy.spkcov(str(cache.download(url)), spiceypy.bodn2c(spice_name))
    _, last = spiceypy.wnfetd(coverage, spiceypy.wncard(coverage) - 1)
    return pd.Timestamp(spiceypy.et2utc(last, "ISOC", 0))


if __name__ == "__main__":
    load_kernels()

    hourly = pd.date_range(START - PADDING, STOP + PADDING, freq="1h")
    heliospheric_positions(hourly).to_parquet("positions.parquet")

    mio_stop = min(STOP, last_date_in_kernel(MIO_KERNEL, "MMO"))
    print(f"Mio trajectory available until {mio_stop}")
    mio_dates = pd.date_range(START, mio_stop, freq="10min", inclusive="left")
    mio_around_mercury(mio_dates).to_parquet("mio.parquet")
