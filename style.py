"""Colours and chart styling, kept apart from the app so they are easy to change.

There are two sets of colours, LIGHT and DARK. The app picks one to match the page.
The page's own background, text and font are set in .streamlit/config.toml.
"""
from types import SimpleNamespace

# The spacecraft colours were chosen to stay distinct for colour-blind readers,
# so check them again if you change one.
LIGHT = SimpleNamespace(
    background="#ffffff",
    grid="#ccd3da",
    text="#14181d",
    muted="#5c6670",
    accent="#1d4ed8",        # BepiColombo, and Mio in the solar wind
    sun="#f5b700",
    mercury="#7d8790",
    wind_area="#dbe6ff",     # solar wind side of the bow shock
    shocked_area="#e6e8eb",  # Mercury's side of the bow shock
    faded=0.45,              # opacity of alignments when Mio is mostly not in the solar wind
    bodies={
        "BepiColombo": "#1d4ed8",
        "PSP": "#d9480f",
        "Solar Orbiter": "#d63fb0",
        "STEREO-A": "#c9a400",
        "Earth": "#12a06a",
        "Mars": "#7a2e1d",
        "Venus": "#8b5cf6",
    },
)
DARK = SimpleNamespace(
    background="#17191c",
    grid="#3c434a",
    text="#eceef0",
    muted="#a3abb3",
    accent="#5b8cff",
    sun="#f5b700",
    mercury="#8a939c",
    wind_area="#1f3260",
    shocked_area="#2b2f34",
    faded=0.6,
    bodies={
        "BepiColombo": "#5b8cff",
        "PSP": "#f0701a",
        "Solar Orbiter": "#e65cc4",
        "STEREO-A": "#e6c84a",
        "Earth": "#12a06a",
        "Mars": "#9a4a3a",
        "Venus": "#c4b5fd",
    },
)
SYMBOLS = {
    "BepiColombo": "star",
    "PSP": "triangle-up",
    "Solar Orbiter": "square",
    "STEREO-A": "diamond",
    "Earth": "circle",
    "Mars": "cross",
    "Venus": "hexagon",
}


def label_font(colors):
    """Names on the charts, with an edge in the background colour, readable on top of lines."""
    return dict(color=colors.text, size=14, shadow=", ".join([f"0 0 3px {colors.background}"] * 4))


def apply_style(fig, height, colors):
    """Give a plotly figure the same look as the page."""
    fig.update_layout(
        height=height,
        showlegend=False,
        paper_bgcolor=colors.background,
        plot_bgcolor=colors.background,
        font=dict(family="IBM Plex Sans, sans-serif", color=colors.text, size=13),
        margin=dict(l=10, r=10, t=10, b=10),
    )
    return fig
