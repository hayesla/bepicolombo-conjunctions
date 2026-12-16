import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import Angle, angular_separation
from sunpy.sun import constants as sun_constants

SOLAR_ROTATION = sun_constants.sidereal_rotation_rate.to_value(u.deg / u.day)  # 14.18

ALL_PARTNERS = ["PSP", "Solar Orbiter", "STEREO-A", "Earth", "Mars", "Venus"]
IMAGING_PARTNERS = ["Solar Orbiter", "STEREO-A", "Earth"]


def wrap(angle):
    """Put an angle in the range -180 to 180."""
    return Angle(angle, u.deg).wrap_at(180 * u.deg).value


def travel_time(distance, wind_speed):
    """Days the solar wind takes to cover a distance."""
    distance = u.Quantity(distance, u.AU)
    wind_speed = wind_speed * u.km / u.s
    return (distance / wind_speed).to_value(u.day)


# Each function below returns (longitude offset, latitude offset, delay) at every time. The delay is
# how many days after BepiColombo the partner is in the right place, so it is zero for most types.
# `bepi` and `partner` are tables with columns day, lon_inertial, lat and r.
def radial(bepi, partner, wind_speed):
    """Same longitude at the same time."""
    return wrap(partner.lon_inertial - bepi.lon_inertial), partner.lat - bepi.lat, np.zeros(len(bepi))


def parker_spiral(bepi, partner, wind_speed):
    """Same Parker spiral field line at the same time."""
    winding = SOLAR_ROTATION * travel_time(partner.r - bepi.r, wind_speed)
    lon_offset = wrap(partner.lon_inertial - bepi.lon_inertial + winding)
    return lon_offset, partner.lat - bepi.lat, np.zeros(len(bepi))


def same_plasma(bepi, partner, wind_speed):
    """Same longitude once the solar wind has travelled between the two.

    The partner moves while the wind travels, so the delay is found by iteration.
    A negative delay means the partner saw the plasma first.
    """
    partner_lon = np.unwrap(partner.lon_inertial, period=360)
    delay = np.zeros(len(bepi))
    for _ in range(25):
        partner_r = np.interp(bepi.day + delay, partner.day, partner.r)
        delay = (delay + travel_time(partner_r - bepi.r, wind_speed)) / 2

    arrival = bepi.day + delay
    lon = np.interp(arrival, partner.day, partner_lon)
    lat = np.interp(arrival, partner.day, partner.lat)
    return wrap(lon - bepi.lon_inertial), lat - bepi.lat, delay


def quadrature(bepi, partner, wind_speed):
    """90 degrees apart seen from the Sun. Latitude is not restricted."""
    angle = angular_separation(np.radians(bepi.lon_inertial), np.radians(bepi.lat),
                               np.radians(partner.lon_inertial), np.radians(partner.lat))
    return np.degrees(angle) - 90, np.zeros(len(bepi)), np.zeros(len(bepi))


ALIGNMENTS = {
    "Radial": (radial, ALL_PARTNERS),
    "Parker spiral": (parker_spiral, ALL_PARTNERS),
    "Same plasma": (same_plasma, ALL_PARTNERS),
    "Quadrature": (quadrature, IMAGING_PARTNERS),
}


def outside_bow_shock(x, y, z):
    """True where Mio is in the solar wind, for the mean shock of Winslow et al. (2013).

    Positions are in Mercury radii, with x pointing into the wind (see in_solar_wind).
    The shape is a conic section (Slavin et al. 2009). The numbers are Winslow's best fit after
    correcting for Mach number, which puts the nose of the shock at 1.96 Mercury radii.
    Daragh's probabilities can replace this function.
    """
    focus, size, eccentricity, dipole_offset = 0.5, 2.9, 1.02, 0.196
    from_axis = np.hypot(y, z - dipole_offset)
    from_focus = np.hypot(x - focus, from_axis)
    # Conic section r = p * e / (1 + e * cos(angle)), rearranged to avoid dividing by zero
    return from_focus + eccentricity * (x - focus) > size * eccentricity


def in_solar_wind(x, y, z, mercury_speed, wind_speed):
    """True where a position in Mercury Solar Orbital axes is in the solar wind.

    Mercury moves sideways at 39 to 59 km/s, so it meets the wind at a slight angle, like
    running through rain. This turns the axes by that angle (aberration), so x points into the
    wind and not at the Sun, and then tests the bow shock.
    """
    tilt = np.arctan2(mercury_speed, wind_speed)
    x_into_wind = x * np.cos(tilt) - y * np.sin(tilt)
    y_across_wind = x * np.sin(tilt) + y * np.cos(tilt)
    return outside_bow_shock(x_into_wind, y_across_wind, z)


def solar_wind_fraction(mio, times, wind_speed):
    """Fraction of time Mio spends in the solar wind, averaged over three 9.3 hour orbits.

    NaN where there is no orbit.
    """
    outside = in_solar_wind(mio.x, mio.y, mio.z, mio.mercury_speed, wind_speed).astype(float)
    average = pd.Series(outside.values, index=pd.DatetimeIndex(mio.time)).rolling("28h", center=True).mean()
    return average.reindex(times, method="nearest", tolerance=pd.Timedelta("1h")).values


def mio_orbit(mio, time, wind_speed):
    """One 9.3 hour Mio orbit centred on this time, seen face on. Distances in Mercury radii.

    The orbit passes over Mercury's poles, so "north" is one direction in its plane. "across" is
    the other, positive towards the furthest point of the orbit.
    Also returns the longitude of that furthest point: 0 is towards the Sun, 90 is dusk.
    """
    half_orbit = pd.Timedelta("4h40min")
    orbit = mio[mio.time.between(time - half_orbit, time + half_orbit)]
    furthest = orbit.loc[(orbit.x**2 + orbit.y**2 + orbit.z**2).idxmax()]
    longitude = np.arctan2(furthest.y, furthest.x)
    orbit = orbit.assign(
        across=orbit.x * np.cos(longitude) + orbit.y * np.sin(longitude),
        north=orbit.z,
        in_wind=in_solar_wind(orbit.x, orbit.y, orbit.z, orbit.mercury_speed, wind_speed))
    return orbit, np.degrees(longitude)


def find_alignments(positions, mio, start, stop, wind_speed, lon_tolerance, lat_tolerance):
    """Table with one row for every period when two spacecraft line up."""
    bodies = {name: table.reset_index(drop=True) for name, table in positions.groupby("body")}
    bepi = bodies["BepiColombo"]
    in_window = (bepi.time >= start) & (bepi.time <= stop)
    mio_in_wind = in_solar_wind(mio.x, mio.y, mio.z, mio.mercury_speed, wind_speed)
    mio_in_wind.index = pd.DatetimeIndex(mio.time)
    mio_time_step = mio.time[1] - mio.time[0]

    rows = []
    for kind, (offsets, partners) in ALIGNMENTS.items():
        for partner in partners:
            lon_offset, lat_offset, delay = offsets(bepi, bodies[partner], wind_speed)
            aligned = (in_window
                       & (np.abs(lon_offset) <= lon_tolerance)
                       & (np.abs(lat_offset) <= lat_tolerance))
            miss = np.hypot(lon_offset, lat_offset)

            # Give each unbroken run of aligned times its own number
            run_number = (aligned != aligned.shift()).cumsum()
            for _, run in bepi[aligned].groupby(run_number[aligned]):
                best = miss[run.index].idxmin()
                run_start, run_stop = run.time.iloc[0], run.time.iloc[-1]

                # Where Mio is during the alignment itself, which can be shorter than one orbit
                mio_during = mio_in_wind[run_start:run_stop]
                mio_points_expected = (run_stop - run_start) / mio_time_step + 1

                partner_day = bepi.day[best] + delay[best]
                # Quadrature ignores latitude when searching, but the true offset is still useful
                true_lat_offset = bodies[partner].lat[best] - bepi.lat[best]
                rows.append({
                    "type": kind,
                    "partner": partner,
                    "start": run_start,
                    "best": bepi.time[best],
                    "stop": run_stop,
                    "partner_time": (bepi.time[best] + pd.Timedelta(days=delay[best])).round("min"),
                    "lon_offset": lon_offset[best],
                    "lat_offset": true_lat_offset if kind == "Quadrature" else lat_offset[best],
                    "r_bepi": bepi.r[best],
                    "r_partner": np.interp(partner_day, bodies[partner].day, bodies[partner].r),
                    "mio_in_wind": mio_during.mean(),  # NaN if there is no Mio data
                    "mio_coverage": len(mio_during) / mio_points_expected,  # share of the period with Mio data
                })
    columns = ["type", "partner", "start", "best", "stop", "partner_time", "lon_offset", "lat_offset",
               "r_bepi", "r_partner", "mio_in_wind", "mio_coverage"]
    return pd.DataFrame(rows, columns=columns).sort_values("best", ignore_index=True)
