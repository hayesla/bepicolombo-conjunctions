from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from alignments import (ALIGNMENTS, ALL_PARTNERS, SOLAR_ROTATION, find_alignments,
                        in_solar_wind, mio_orbit, solar_wind_fraction, travel_time, wrap)
from style import DARK, LIGHT, SYMBOLS, apply_style, label_font

START = pd.Timestamp("2027-07-03")
STOP = pd.Timestamp("2027-12-26")
TRAIL = pd.Timedelta("10D")
MAP_SIZES = {
    "0.5 AU": (0.55, [0.1, 0.2, 0.3, 0.4, 0.5]),
    "1 AU": (1.15, [0.25, 0.5, 0.75, 1]),
    "Mars": (1.7, [0.5, 1, 1.5]),
}


@st.cache_data
def load_data():
    """Positions of every body, the times they are given at, and Mio's orbit."""
    positions = pd.read_parquet("positions.parquet")
    positions["day"] = (positions.time - START) / pd.Timedelta("1D")
    times = pd.DatetimeIndex(positions.loc[positions.body == "BepiColombo", "time"])
    return positions, times, pd.read_parquet("mio.parquet")


@st.cache_data
def get_mio_fraction(wind_speed):
    """Fraction of its orbit Mio spends in the solar wind, 
    at the same times as the positions."""
    _, times, mio = load_data()
    return solar_wind_fraction(mio, times, wind_speed)


@st.cache_data
def get_alignments(wind_speed, lon_tolerance, lat_tolerance):
    positions, _, mio = load_data()
    return find_alignments(positions, mio, START, STOP,
                           wind_speed, lon_tolerance, lat_tolerance)


def label_position(name, lon, r, max_distance):
    """Where a name goes around its marker: Bepi's 
    above, the rest below, to keep them apart."""
    distance_right = r * np.sin(np.radians(lon))  # Earth is at the bottom, so this is across the page
    near_right_edge = distance_right > 0.7 * max_distance
    side = "center" if near_right_edge else "right"  # centred names do not run off the page
    return f"top {side}" if name == "BepiColombo" else f"bottom {side}"


def draw_map(positions, partners, time, wind_speed, map_size, height):
    """Positions, recent paths and Parker spirals. 
    Earth is at the bottom."""
    max_distance, rings = MAP_SIZES[map_size]
    fig = go.Figure()
    distances = np.linspace(0.01, max_distance, 200)
    recent = positions[positions.time.between(time - TRAIL, time)]

    for name in reversed(["BepiColombo"] + partners):  # BepiColombo last, so it is on top
        path = recent[recent.body == name]
        now = path.iloc[-1]
        if now.r > max_distance:
            continue
        is_bepi = name == "BepiColombo"
        color = colors.bodies[name]

        fig.add_scatterpolar(  # last ten days
            r=path.r, theta=path.lon, mode="lines", hoverinfo="skip",
            line=dict(color=color, width=6), opacity=0.25)
        fig.add_scatterpolar(  # Parker spiral
            r=distances, theta=now.lon - SOLAR_ROTATION * travel_time(distances - now.r, wind_speed),
            mode="lines", hoverinfo="skip",
            line=dict(color=color, width=3 if is_bepi else 1.2), opacity=0.95 if is_bepi else 0.55)
        fig.add_scatterpolar(
            r=[now.r], theta=[now.lon], mode="markers+text",
            text=[f"<b>{name}</b>"], textposition=label_position(name, now.lon, now.r, max_distance),
            textfont=label_font(colors), cliponaxis=False,
            marker=dict(color=color, symbol=SYMBOLS[name], size=20 if is_bepi else 13,
                        line=dict(color=colors.background, width=1.5)),
            hovertemplate=(f"{name}<br>{now.r:.2f} AU<br>longitude {now.lon:z.1f}° (Stonyhurst)"
                           f"<br>latitude {now.lat:.1f}°<extra></extra>"))

    fig.add_scatterpolar(r=[0], theta=[0], mode="markers", hoverinfo="skip",
                         marker=dict(color=colors.sun, size=14))
    fig.update_polars(
        bgcolor=colors.background,
        angularaxis=dict(rotation=-90, direction="counterclockwise", showticklabels=False,
                         showgrid=False, showline=False, ticks=""),
        radialaxis=dict(range=[0, max_distance], angle=90, tickangle=90, tickvals=rings,
                        ticksuffix=" AU", tickfont=dict(color=colors.muted),
                        gridcolor=colors.grid, griddash="dot", showline=False, ticks=""))
    return apply_style(fig, height, colors)


def offsets_now(positions, partners, time, wind_speed):
    """How far each partner is from lining 
    up with BepiColombo at this moment."""
    now = positions[positions.time == time].set_index("body")
    bepi, others = now.loc["BepiColombo"], now.loc[partners]
    longitude = wrap(others.lon_inertial - bepi.lon_inertial)
    winding = SOLAR_ROTATION * travel_time(others.r - bepi.r, wind_speed)
    return pd.DataFrame({
        "Radial": longitude,
        "Spiral": wrap(longitude + winding),
        "Latitude": others.lat - bepi.lat,
        "AU": others.r,
    })


def highlight_aligned(table, lon_tolerance, lat_tolerance):
    """Coloured cells where longitude and 
    latitude are both within tolerance."""
    def styles(column):
        aligned = (column.abs() <= lon_tolerance) & (table["Latitude"].abs() <= lat_tolerance)
        return np.where(aligned, f"background-color: {colors.accent}; color: {colors.background}", "")
    return (table.style.apply(styles, subset=["Radial", "Spiral"])
            .format("{:.0f}", subset=["Radial", "Spiral", "Latitude"])
            .format("{:.2f}", subset=["AU"]))


def add_sun_direction(fig, longitude):
    """Yellow point saying where the Sun is, below the orbit.

    The view turns with the orbit. `longitude` is the direction 
    of the right of the plot,
    where 0 is towards the Sun and 90 is dusk.
    """
    directions = [  # text, position across the plot, marker, side of the marker for the text
        ("Sun this way →", 6.1, "circle", "middle left"),
        ("Sun is mostly towards you", 6.1, "circle-dot", "middle left"),
        ("← Sun this way", -3.1, "circle", "middle right"),
        ("Sun is mostly behind the page", 6.1, "circle-x", "middle left"),
    ]
    text, across, symbol, text_side = directions[round(longitude / 90) % 4]
    fig.add_scatter(x=[across], y=[-3.15], mode="markers+text", text=[f"<b>{text}</b>"],
                    textposition=text_side, textfont=label_font(colors),
                    marker=dict(color=colors.sun, size=16, symbol=symbol,
                                line=dict(color=colors.text, width=1)),
                    hoverinfo="skip", showlegend=False)


def draw_mio_orbit(orbit, longitude, time, wind_speed, height):
    """Mio's orbit seen face on, with the bow shock cut along the same plane."""
    fig = go.Figure()

    # Test every point of the plane against the bow shock, to colour the two sides
    across, north = np.meshgrid(np.linspace(-3.5, 6.5, 400), np.linspace(-3.5, 3.5, 280))
    x = across * np.cos(np.radians(longitude))
    y = across * np.sin(np.radians(longitude))
    in_wind = in_solar_wind(x, y, north, orbit.mercury_speed.mean(), wind_speed)
    fig.add_heatmap(x=across[0], y=north[:, 0], z=in_wind.astype("uint8"), zmin=0, zmax=1,
                    colorscale=[colors.shocked_area, colors.wind_area], showscale=False, hoverinfo="skip")

    fig.add_shape(type="circle", x0=-1, x1=1, y0=-1, y1=1, fillcolor=colors.mercury, line_width=0)
    fig.add_annotation(x=0, y=0, text="Mercury", showarrow=False, font=dict(color=colors.background))

    fig.add_scatter(x=orbit.across, y=orbit.north, mode="lines", hoverinfo="skip",
                    line=dict(color=colors.muted, width=1), showlegend=False)
    for name, part, color in [("In the solar wind", orbit[orbit.in_wind], colors.accent),
                              ("Inside the bow shock", orbit[~orbit.in_wind], colors.muted)]:
        fig.add_scatter(x=part.across, y=part.north, mode="markers", name=name,
                        marker=dict(color=color, size=8), customdata=part.time,
                        hovertemplate=f"%{{customdata|%d %b %H:%M}}<br>{name}<extra></extra>")

    now = orbit[orbit.time == time]
    at_far_end = now.across.max() > 4  # label goes inside the orbit there, so it is not cut off
    fig.add_scatter(x=now.across, y=now.north, mode="markers+text", text=[f"<b>{time.day} {time:%b, %H:%M}</b>"],
                    textposition="middle left" if at_far_end else "top center", textfont=label_font(colors),
                    marker=dict(color=colors.accent if now.in_wind.all() else colors.muted, size=18,
                                line=dict(color=colors.text, width=2)),
                    hoverinfo="skip", showlegend=False)

    add_sun_direction(fig, longitude)
    fig.update_xaxes(range=[-3.5, 6.5], title="Mercury radii", showgrid=False, zeroline=False,
                     constrain="domain")
    fig.update_yaxes(range=[-3.5, 3.5], title="North", showgrid=False, zeroline=False,
                     scaleanchor="x", constrain="domain")
    apply_style(fig, height, colors)
    return fig.update_layout(margin=dict(l=55, b=50, t=40),  # room for the axis labels and legend
                             showlegend=True, legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"))


def side_of_mercury(longitude):
    """Name for a direction around Mercury, where 0 is towards the Sun and 90 is dusk."""
    names = ["day side, towards the Sun", "dusk side", "night side, away from the Sun", "dawn side"]
    return names[round(longitude / 90) % 4]


def solar_wind_seasons(times, mio_fraction):
    """Start and stop of each period when Mio is mostly in the solar wind."""
    mostly = pd.Series(mio_fraction >= 0.5, index=times)[START:STOP]
    run_number = (mostly != mostly.shift()).cumsum()
    return [(run.index[0], run.index[-1]) for _, run in mostly[mostly].groupby(run_number)]


def timeline_rows(labels):
    """Row labels grouped by alignment type, with a blank row between groups."""
    rows = []
    for kind, (_, partners) in ALIGNMENTS.items():
        group = [f"{kind}, {partner}" for partner in partners if f"{kind}, {partner}" in set(labels)]
        if rows and group:
            rows.append(" " * len(rows))  # each blank label has to be different
        rows += group
    return rows


def draw_timeline(alignments, times, mio_fraction, time):
    """Mio's solar wind fraction above one bar for each alignment."""
    labels = alignments["type"] + ", " + alignments["partner"]
    rows = timeline_rows(labels)
    height = 190 + 26 * len(rows)

    fig = make_subplots(rows=2, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[90 / height, 1 - 90 / height])
    in_window = (times >= START) & (times <= STOP)
    fig.add_scatter(x=times[in_window], y=100 * mio_fraction[in_window], row=1, col=1,
                    line=dict(color=colors.accent, width=2), fill="tozeroy",
                    hovertemplate="%{x|%d %b}: %{y:.0f}%<extra>Mio in solar wind</extra>")

    for label, event in zip(labels, alignments.itertuples()):
        mio_text = f"{event.mio_in_wind:.0%}" if event.mio_coverage > 0 else "no data"
        if 0 < event.mio_coverage < 1:
            mio_text += f" (data for only {event.mio_coverage:.0%} of this period)"
        fig.add_bar(
            row=2, col=1, orientation="h", y=[label], base=[event.start],
            x=[max(event.stop - event.start, pd.Timedelta("18h")) / pd.Timedelta("1ms")],
            marker=dict(color=colors.bodies[event.partner], line_width=0, cornerradius=3),
            opacity=1 if event.mio_in_wind >= 0.5 else colors.faded,
            customdata=[event.Index],  # tells jump_from_timeline which alignment was clicked
            unselected=dict(marker_opacity=1),  # do not fade the other bars after a click
            hovertemplate=(f"<b>{label}</b><br>{event.start:%d %b %H:%M} to {event.stop:%d %b %H:%M}"
                           f"<br>Best {event.best:%d %b %H:%M}<br>Mio in solar wind: {mio_text}"
                           "<extra></extra>"))

    for season_start, season_stop in solar_wind_seasons(times, mio_fraction):
        fig.add_vrect(x0=season_start, x1=season_stop, fillcolor=colors.accent, opacity=0.15, line_width=0,
                      layer="below")
    fig.add_vline(x=time, line_color=colors.text, line_width=2)

    fig.update_xaxes(range=[START, STOP], type="date", gridcolor=colors.grid, tickformat="%b",
                     tickvals=[START, *pd.date_range(START, STOP, freq="MS")])
    fig.update_yaxes(title="Mio, %", range=[0, 100], dtick=50, gridcolor=colors.grid, row=1, col=1)
    fig.update_yaxes(categoryorder="array", categoryarray=rows[::-1],
                     range=[-0.5, len(rows) - 0.5], showgrid=False, row=2, col=1)
    fig.update_layout(barmode="overlay", bargap=0.35)
    apply_style(fig, height, colors)
    return fig.update_layout(margin=dict(l=180, b=30))  # room for the row labels


# ---------------------------------------------------------------- clicking an alignment
# Streamlit runs these just before it redraws the page. The "time" and "map_size" values
# belong to the date slider and the map size buttons, so changing them moves the controls.

def jump_to(row):
    """Move the date to the best time of one alignment, and zoom out if the partner is off the map."""
    alignment = st.session_state.alignments.iloc[row]
    st.session_state.time = alignment.best.to_pydatetime()
    map_edge, _ = MAP_SIZES[st.session_state.map_size or "1 AU"]
    if alignment.r_partner > map_edge:
        st.session_state.map_size = "1 AU" if alignment.r_partner < 1.15 else "Mars"


def jump_from_timeline():
    points = st.session_state.timeline.selection.points
    if points:
        jump_to(points[0]["customdata"])


def jump_from_list():
    rows = st.session_state.candidates.selection.rows
    if rows:
        jump_to(rows[0])


def step_time(hours):
    """Move the date slider by a few hours, staying inside its range."""
    new_time = pd.Timestamp(st.session_state.time) + pd.Timedelta(hours=hours)
    st.session_state.time = min(max(new_time, START), STOP).to_pydatetime()


def use_typed_time():
    """Move the date slider to the typed time. The positions are hourly, so use the nearest hour."""
    typed_time = st.session_state.typed_time
    if typed_time is not None:  # it is None if the box is cleared
        st.session_state.time = pd.Timestamp(typed_time).round("1h").to_pydatetime()


# ---------------------------------------------------------------- the page

st.set_page_config(page_title="BepiColombo conjunctions", page_icon="☿", layout="wide")
colors = DARK if st.context.theme.type == "dark" else LIGHT  # used by all the charts below
st.title("BepiColombo conjunction explorer")
st.write("When BepiColombo lines up with the rest of the inner heliosphere, "
         "3 July to 26 December 2027, and whether Mio is likely to be in the solar wind.")

positions, times, mio = load_data()
st.session_state.setdefault("time", datetime(2027, 7, 16, 12))
st.session_state.setdefault("map_size", "1 AU")
is_phone = "Mobile" in st.context.headers.get("User-Agent", "")

chosen = st.pills("Compare BepiColombo with", ALL_PARTNERS, selection_mode="multi",
                  default=["PSP", "Solar Orbiter", "STEREO-A", "Earth", "Mars"])
partners = [name for name in ALL_PARTNERS if name in chosen]  # keep them in the same order

map_column, controls_column = st.columns([3, 2], gap="large")

with controls_column:
    time = pd.Timestamp(st.slider("Date (UTC)", START.to_pydatetime(), STOP.to_pydatetime(),
                                  step=timedelta(hours=1), format="D MMM YYYY, HH:mm", key="time"))

    # the same time again, but as a box you can type in
    st.session_state.typed_time = time.to_pydatetime()
    st.datetime_input("Or type a date and time (UTC, nearest hour)", value=None, min_value=START.to_pydatetime(),
                      max_value=STOP.to_pydatetime(), step=timedelta(hours=1), format="DD/MM/YYYY",
                      key="typed_time", on_change=use_typed_time)

    mio_metric = st.empty()  # filled in below, because it depends on the wind speed
    wind_speed = st.slider("Solar wind speed (km/s)", 250, 800, 400, step=10)
    mio_fraction = get_mio_fraction(wind_speed)
    fraction_now = mio_fraction[times.get_loc(time)]
    mio_metric.metric("Mio's time in the solar wind (average of three orbits)",
              "No orbit data" if np.isnan(fraction_now) else f"{fraction_now:.0%}")

    lon_tolerance = st.slider("Longitude tolerance (degrees)", 2, 20, 10)
    lat_tolerance = st.slider("Latitude tolerance (degrees)", 2, 25, 10)

    st.dataframe(highlight_aligned(offsets_now(positions, partners, time, wind_speed),
                                   lon_tolerance, lat_tolerance))
    st.caption("Degrees from BepiColombo. Highlighted: longitude and latitude both within tolerance.")

with map_column:
    map_size = st.segmented_control("Map size", list(MAP_SIZES), key="map_size") or "1 AU"
    st.plotly_chart(draw_map(positions, partners, time, wind_speed, map_size, height=400 if is_phone else 600),
                    theme=None)

st.header("Mio's orbit around Mercury")
if time > mio.time.max():
    st.info(f"No Mio orbit data after {mio.time.max():%-d %B %Y}.")
else:
    orbit, longitude = mio_orbit(mio, time, wind_speed)
    orbit_column, orbit_text_column = st.columns([3, 2], gap="large")
    with orbit_column:
        st.plotly_chart(draw_mio_orbit(orbit, longitude, time, wind_speed, height=340 if is_phone else 500),
                        theme=None)
    with orbit_text_column:
        in_wind_now = orbit.in_wind[orbit.time == time].all()
        st.metric(f"Mio at {time:%H:%M} UTC on {time.day} {time:%B %Y}",
                  "In the solar wind" if in_wind_now else "Inside the bow shock")
        with st.container(horizontal=True):
            st.button("1 hour earlier", on_click=step_time, args=[-1])
            st.button("1 hour later", on_click=step_time, args=[1])
        st.write(f"The far end of the orbit is on Mercury's **{side_of_mercury(longitude)}**.")
        st.caption("The buttons also move the date slider, the map and the timeline. "
                   "One 9.3 hour orbit seen face on, with a dot every 10 minutes. The blue area is "
                   "solar wind and the grey area is Mercury's side of the mean bow shock. As Mercury "
                   "goes round the Sun the orbit points in a new direction, so the grey area changes "
                   "shape.")

st.header("When the alignments happen")
st.caption("Click a bar to move the map to its best time. Blue marks when Mio spends at least half "
           "its orbit outside the mean bow shock, averaged over three orbits. Faded bars are alignments "
           "when Mio is mostly inside the bow shock, or has no data.")
only_solar_wind = st.toggle("Only when Mio is mostly in the solar wind", value=False)
all_alignments = get_alignments(wind_speed, lon_tolerance, lat_tolerance)
all_alignments = all_alignments[all_alignments.partner.isin(partners)].reset_index(drop=True)
alignments = all_alignments
if only_solar_wind:
    alignments = alignments[alignments.mio_in_wind >= 0.5].reset_index(drop=True)
st.session_state.alignments = alignments  # so a click can look up its alignment

if alignments.empty:
    st.info("Nothing matches. Try wider tolerances, or compare with more spacecraft.")
else:
    st.plotly_chart(draw_timeline(alignments, times, mio_fraction, time), theme=None,
                    key="timeline", on_select=jump_from_timeline, selection_mode="points")

    st.header("Candidate list")
    st.caption(f"{len(alignments)} of {len(all_alignments)} alignments. Tick a row to move the map "
               "to its best time. **Lon.** and **Lat.** are the offsets from a perfect alignment. All times are UTC at BepiColombo, except **Partner time**: for same plasma, "
               "that is when the partner is in the same solar wind. **Mio in wind** is for the alignment "
               "itself, and **Mio data** is how much of it the Mio orbit file covers. Alignments touching "
               f"{START:%-d %B} or {STOP:%-d %B} are cut off there, so the true best time may be outside.")
    st.dataframe(alignments.round({"mio_in_wind": 2, "mio_coverage": 2}), hide_index=True,
                 key="candidates", on_select=jump_from_list, selection_mode="single-row", column_config={
        "type": "Type",
        "partner": "Partner",
        "start": st.column_config.DatetimeColumn("Start", format="D MMM, HH:mm"),
        "best": st.column_config.DatetimeColumn("Best", format="D MMM, HH:mm"),
        "stop": st.column_config.DatetimeColumn("Stop", format="D MMM, HH:mm"),
        "partner_time": st.column_config.DatetimeColumn("Partner time", format="D MMM, HH:mm"),
        "lon_offset": st.column_config.NumberColumn("Lon.", format="%.1f°"),
        "lat_offset": st.column_config.NumberColumn("Lat.", format="%.1f°"),
        "r_bepi": st.column_config.NumberColumn("Bepi AU", format="%.2f"),
        "r_partner": st.column_config.NumberColumn("Partner AU", format="%.2f"),
        "mio_in_wind": st.column_config.ProgressColumn("Mio in wind", min_value=0, max_value=1,
                                                       format="percent", width=90),
        "mio_coverage": st.column_config.NumberColumn("Mio data", format="percent"),
    })
    st.download_button("Download as CSV", alignments.to_csv(index=False), "conjunctions.csv")

st.header("Movies and plots")
st.caption("These were made in the notebooks, so they don't change with the sliders above.")
two_days_tab, mercury_year_tab, wind_speed_tab, mio_tab = st.tabs(
    ["Movie: two days", "Movie: a Mercury year", "Effect of wind speed", "Mio's whole season"])
with two_days_tab:
    st.video("notebooks/plots/mio_two_days.mp4")
    st.caption("Mio crossing the mean bow shock from 15 to 17 July 2027, around the PSP alignment on 16 July, "
               "for a 400 km/s wind.")
with mercury_year_tab:
    st.video("notebooks/plots/mio_mercury_year.mp4")
    st.caption("How Mio's whole orbit swings in and out of the solar wind as Mercury goes round the Sun, from 5 July to "
               "the end of September 2027, for a 400 km/s wind.")
with wind_speed_tab:
    st.image("notebooks/plots/wind_speed_parker_spiral.png", width=900)
    st.caption("How far each spacecraft is from BepiColombo's Parker spiral. If a dark band leans, the date of the "
               "alignment depends on the wind speed.")
with mio_tab:
    st.image("notebooks/plots/mio_overview.png", width=900)
    st.caption("How much of its time Mio spends in the solar wind, averaged over three orbits, for three wind speeds.")

st.header("What this does and doesn't know")
st.markdown("""
**Alignment types**
- **Radial:** same longitude at the same time.
- **Parker spiral:** same nominal Parker field line at the same time.
- **Same plasma:** same longitude after the solar wind travel time.
- **Quadrature:** 90 degrees apart seen from the Sun, with no latitude limit. The partner has a
  side-on view of a CME leaving the Sun towards Mercury. Seeing it at Mercury itself needs a
  heliospheric imager pointing the right way.

**Solar wind speed.** Taken as constant from the Sun outwards. It matters most for the Parker spiral:
300 instead of 400 km/s moves Earth's July alignment by 5 days.

**Positions.** From SPICE kernels, read with sunpy. BepiColombo is taken to be at Mercury.

**Mio in the solar wind.** Uses Mio's planned orbit and the mean bow shock of Winslow et al. (2013),
from their fit corrected for Mach number (nose at 1.96 Mercury radii).
The shock is tilted by 3 to 13 degrees, depending on the wind speed, because Mercury moves through
the wind as it orbits. It ignores shock motion, and Mio's power and thermal limits.
For alignments of a few hours, the result depends on exactly where Mio is in its orbit, which may change.
""")

st.divider()
with st.container(horizontal=True, vertical_alignment="center"):
    st.image("images/sunpy_icon.svg", width=48)
    st.caption("Built with [sunpy](https://sunpy.org). Orbits from ESA and NASA SPICE kernels. Bow shock from "
               "[Winslow et al. (2013)](https://doi.org/10.1002/jgra.50237).")
