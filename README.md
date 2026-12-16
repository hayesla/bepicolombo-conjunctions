# BepiColombo conjunction explorer

https://bepicolombo-conjunctions.streamlit.app/

This is a little app to find when BepiColombo lines up with other spacecraft and planets between
3 July and 26 December 2027 (LTP2), and whether Mio is likely to be in the solar wind at the time.


## What it looks for

- **Radial:** both at the same longitude at the same time.
- **Parker spiral:** both on the same Parker spiral field line at the same time.
- **Same plasma:** the same solar wind passes one and then the other.
- **Quadrature:** 90 degrees apart as seen from the Sun.

You can change the solar wind speed and how close the line-up has to be, click on an alignment to jump to it, and download the list as a CSV.

## How it works

It uses [sunpy](https://sunpy.org) for the coordinates and to read the SPICE kernels from ESA and
NASA, and [astropy](https://www.astropy.org) for the units.

1. `make_positions.py` works out where everything is and saves it in two small files,
   `positions.parquet` and `mio.parquet`.
2. `alignments.py` uses those to find the alignments. It also checks if Mio is outside Mercury's bow
   shock, using the average shape from
   [Winslow et al. (2013)](https://doi.org/10.1002/jgra.50237), tilted to allow for Mercury's motion.
3. `app.py` is the Streamlit page, and the colours are in `style.py`.

The online app only reads the two saved files, so it doesn't need SPICE or the kernels.

## Run it yourself

    pip install "sunpy[all]" spiceypy streamlit plotly pyarrow
    streamlit run app.py

The position files are already here. You only need to make them again if you change the dates or the
kernels (listed in `kernels.py`). The first time, this downloads about 300 MB:

    python make_positions.py

## Things to keep in mind

- The bow shock is an average shape. The real one moves in and out, so treat the Mio percentages as
  a guide.
- The solar wind speed is constant, which matters most for the Parker spiral dates.
- BepiColombo is taken to be at Mercury.
- Mio's power and thermal limits are not included.
- ESA's latest planned orbit for Mio stops on 9 December 2027, so the app has no Mio data after that.
  An older ESA file goes further, and suggests Mio is inside the bow shock for the rest of December.
- The STEREO-A orbit is a long range prediction made in 2017.

## Thanks

I had help from Claude (Anthropic) in writing the code and checking the physics.
