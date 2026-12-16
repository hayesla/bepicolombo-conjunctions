from sunpy.coordinates import spice
from sunpy.data import cache

ESA = "http://spiftp.esac.esa.int/data/SPICE"
SPDF = "https://spdf.gsfc.nasa.gov/pub/data/psp/ephemeris/spice"
STEREO = "https://soho.nascom.nasa.gov/solarsoft/stereo/gen/data/spice"

# ESA's latest file for Mio's orbit stops on 9 December 2027, so the app has no Mio data after that.
# (An older one, bc_mmo_mlt_50038_20261207_20290220_v01.bsp, goes to 2029 but puts Mio at a
# different point along its orbit, so don't mix the two.)
# The dates in the filename are its start and end. When ESA releases a longer file, change the name
# here and run make_positions.py again. The app finds the new end date itself.
MIO_KERNEL = f"{ESA}/BEPICOLOMBO/kernels/spk/bc_mmo_jlp_20261209_20271210_v01.bsp"


KERNELS = [
    # Leap seconds, then the Sun and planets
    f"{ESA}/BEPICOLOMBO/kernels/lsk/naif0012.tls",
    f"{ESA}/BEPICOLOMBO/kernels/spk/de432s.bsp",
    # BepiColombo's definitions of frames, including Mercury Solar Orbital (BC_MSO)
    f"{ESA}/BEPICOLOMBO/kernels/fk/bc_sci_v13.tf",
    # other pacecraft trajectories
    MIO_KERNEL,
    f"{ESA}/SOLAR-ORBITER/kernels/spk/solo_ANC_soc-orbit-stp_20200210-20301120_442_V1_00600_V01.bsp",
    f"{SPDF}/ephemerides/spp_nom_20180812_20300101_v043_PostV7.bsp",  # 235 MB
    f"{STEREO}/epm/ahead/ahead_2017_061_5295day_predict.epm.bsp",
]

def load_kernels():
    """Download (first time only) and load every kernel."""
    files = [str(cache.download(url)) for url in KERNELS]
    spice.initialize(files)
