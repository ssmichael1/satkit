# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Orbital Mean-Element Message
#
# Orbital Mean-Element Messages (OMMs) are a standardized data product defined by the CCSDS *Orbit Data Messages* standard ([CCSDS 502.0-B-3](../../guide/references/#ccsds502)) for exchanging satellite orbital elements in a machine-readable way. They contain the same orbital parameters as TLEs but in a more structured format, and are growing in popularity as the modern replacement for TLE distribution.
#
# OMMs are available from [CelesTrak](https://celestrak.org) and [Space-Track](https://www.space-track.org) in multiple encodings:
#
# - **JSON** — the most common and straightforward format
# - **XML** — more verbose with deeper hierarchy, but widely supported
# - **KVN** — key-value notation; imposes very little structure
# - **CSV** — a header row of the OMM keywords and one row per object. Not a CCSDS encoding, but the most compact one, and what a CelesTrak GP query returns when no `FORMAT` is given
#
# `satkit` supports SGP4 propagation of OMMs represented as Python dictionaries. KVN is **not** supported. The helper `sk.omm_from_url(url)` fetches an OMM endpoint, auto-detects JSON, XML or CSV, and returns a list of dictionaries that can be passed directly to `sk.sgp4` — no external HTTP or XML libraries needed.
#
# > **Note:** OMMs are the only way to get objects catalogued since July 2026 from CelesTrak; see [Catalog numbers above 99,999](../../guide/tle/#catalog-numbers-above-99999).

# %% [markdown]
# ## Example 1: An OMM as a dictionary
#
# Propagate an OMM for the International Space Station with SGP4, and convert to geodetic coordinates. The OMM is a Python dictionary with the standard CCSDS field names, which is exactly what a JSON OMM decodes to.
#
# The element set is pinned so that the page is reproducible. To work with the latest one instead, `sk.omm_from_url` fetches it from CelesTrak; it detects JSON, XML or CSV from the response and returns a list of dictionaries of this shape in each case:
#
# ```python
# url = "https://celestrak.org/NORAD/elements/gp.php?CATNR=25544&FORMAT=json"  # or xml, csv
# omm = sk.omm_from_url(url)[0]
# ```
#
# CelesTrak throttles repeated identical queries; see [Loading from URLs](../../guide/tle/#loading-from-urls).

# %%
import satkit as sk

# An OMM for the ISS (epoch 2026-08-29T15:50:02.012064), as the dictionary a
# JSON OMM decodes to. sk.sgp4 accepts it directly.
ISS_OMM = {
    "OBJECT_NAME": "ISS (ZARYA)",
    "OBJECT_ID": "1998-067A",
    "EPOCH": "2026-08-29T15:50:02.012064",
    "MEAN_MOTION": 15.48929126,
    "ECCENTRICITY": 0.0004994,
    "INCLINATION": 51.6318,
    "RA_OF_ASC_NODE": 296.4399,
    "ARG_OF_PERICENTER": 88.0334,
    "MEAN_ANOMALY": 272.1226,
    "EPHEMERIS_TYPE": 0,
    "CLASSIFICATION_TYPE": "U",
    "NORAD_CAT_ID": 25544,
    "ELEMENT_SET_NO": 999,
    "REV_AT_EPOCH": 58314,
    "BSTAR": 0.00011198,
    "MEAN_MOTION_DOT": 5.709e-05,
    "MEAN_MOTION_DDOT": 0
}
omm = [ISS_OMM]

# Get a representative time from the OMM epoch
epoch = sk.time(omm[0]["EPOCH"])
# Create a list of times — once every 10 minutes
time_array = [epoch + sk.duration(minutes=i * 10) for i in range(6)]

# TEME (inertial) output from SGP4
pTEME, _vTEME = sk.sgp4(omm[0], time_array)

# Rotate to Earth-fixed
pITRF = [q * p for q, p in zip(sk.frametransform.rotation(sk.frame.TEME, sk.frame.ITRF, time_array), pTEME)]

# Geodetic coordinates of space station at given times
coord = [sk.itrfcoord(x) for x in pITRF]

# %% [markdown]
# ## Example 2: Ground track
#
# The same dictionary propagated over roughly one orbit, rotated to the Earth-fixed frame and plotted as a ground track. An OMM fetched as XML or CSV gives the same dictionary, so nothing downstream of the load changes with the encoding; Example 3 shows that for all three.

# %%
import satkit as sk
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

if Path("../satkit.mplstyle").is_file():
    import scienceplots  # register the documentation styles
    plt.style.use(["science", "no-latex", "../satkit.mplstyle"])
# %config InlineBackend.figure_formats = ['svg']
import warnings
warnings.filterwarnings("ignore", "Downloading")
import cartopy.crs as ccrs
import cartopy.feature as cfeature

omm = ISS_OMM

# Get a representative time from the OMM epoch
epoch = sk.time(omm["EPOCH"])
# Time array spanning roughly one orbit at 1-minute cadence
time_array = [epoch + sk.duration(minutes=i) for i in range(97)]

# TEME (inertial) output from SGP4
pTEME, _vTEME = sk.sgp4(omm, time_array)

# Rotate to Earth-fixed
pITRF = [q * p for q, p in zip(sk.frametransform.rotation(sk.frame.TEME, sk.frame.ITRF, time_array), pTEME)]

coord = [sk.itrfcoord(x) for x in pITRF]

lat, lon, alt = zip(*[(c.latitude_deg, c.longitude_deg, c.altitude) for c in coord])

# Break ground track at longitude discontinuities (date line crossings)
lon_arr, lat_arr = np.array(lon), np.array(lat)
breaks = np.where(np.abs(np.diff(lon_arr)) > 180)[0] + 1
lon_segs = np.split(lon_arr, breaks)
lat_segs = np.split(lat_arr, breaks)

fig, ax = plt.subplots(figsize=(10, 5), subplot_kw={"projection": ccrs.PlateCarree()})
ax.add_feature(cfeature.LAND, facecolor="lightgray")
ax.add_feature(cfeature.BORDERS, linewidth=0.5)
ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
for lo, la in zip(lon_segs, lat_segs):
    ax.plot(lo, la, linewidth=1.5, color="C0", transform=ccrs.PlateCarree())
ax.set_title("ISS Ground Track")
ax.set_global()
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot([t.to_datetime() for t in time_array], np.array(alt) / 1e3)
ax.set_xlabel("Time")
ax.set_ylabel("Altitude (km)")
ax.set_title("ISS Altitude vs Time")
fig.autofmt_xdate()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Example 3: Loading local OMM files
#
# Bulk catalog downloads from Space-Track or CelesTrak usually land on disk as JSON, XML or CSV *files*. `sk.omm_from_file` reads all three, detecting the format from the content, and `sk.omm_from_text` does the same for text already in memory; both return the same list of dictionaries as `sk.omm_from_url`. A dictionary from the standard-library `json` module (or `xmltodict` for XML), with its standard CCSDS field names, can also be passed straight to `sk.sgp4`.
#
# Two notes on the dictionary route:
#
# - satkit consumes the SGP4-relevant fields (`EPOCH`, mean elements, `BSTAR`, mean-motion derivatives) and validates `MEAN_ELEMENT_THEORY` / `TIME_SYSTEM` if present; other CCSDS fields (mass, cross-sections, covariance, …) are simply ignored — they remain available in your dictionary.
# - For CCSDS XML, `xmltodict` produces the nested `body → segment → data` structure; satkit understands the nested `meanElements` / `tleParameters` groups directly, so you only need to navigate down to the `data` element.

# %%
import json
import tempfile
import os

# --- JSON file -----------------------------------------------------------
# Write a small single-satellite OMM JSON file, standing in for a
# Space-Track / CelesTrak bulk download saved to disk.
omm_json = """[{
  "OBJECT_NAME": "ISS (ZARYA)", "OBJECT_ID": "1998-067A",
  "EPOCH": "2021-10-02T14:10:59.999", "TIME_SYSTEM": "UTC",
  "MEAN_ELEMENT_THEORY": "SGP4",
  "MEAN_MOTION": "15.48915330", "ECCENTRICITY": "0.0007417",
  "INCLINATION": "51.6432", "RA_OF_ASC_NODE": "351.4697",
  "ARG_OF_PERICENTER": "130.5364", "MEAN_ANOMALY": "329.6482",
  "BSTAR": "0.0001027", "MEAN_MOTION_DOT": "0.00016717",
  "MEAN_MOTION_DDOT": "0"
}]"""
with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
    fh.write(omm_json)
    json_path = fh.name

# sk.omm_from_file detects JSON, XML or CSV from the content and returns the
# same list of dicts as sk.omm_from_url. (Plain json.load works too: sgp4
# accepts the raw dict, quoted numbers and all.)
omm_list = sk.omm_from_file(json_path)
os.unlink(json_path)

epoch = sk.time(omm_list[0]["EPOCH"])
p_json, v_json = sk.sgp4(omm_list[0], epoch + sk.duration(minutes=30))
print(f"Position from JSON file (m): {p_json}")

# --- XML text ------------------------------------------------------------
# The same OMM in CCSDS XML. sk.omm_from_text parses it directly; no XML
# library or tree-walking needed.
omm_xml = """<?xml version="1.0" encoding="UTF-8"?>
<ndm><omm id="CCSDS_OMM_VERS" version="2.0">
  <body><segment>
    <metadata>
      <OBJECT_NAME>ISS (ZARYA)</OBJECT_NAME><OBJECT_ID>1998-067A</OBJECT_ID>
      <CENTER_NAME>EARTH</CENTER_NAME><REF_FRAME>TEME</REF_FRAME>
      <TIME_SYSTEM>UTC</TIME_SYSTEM>
      <MEAN_ELEMENT_THEORY>SGP4</MEAN_ELEMENT_THEORY>
    </metadata>
    <data>
      <meanElements>
        <EPOCH>2021-10-02T14:10:59.999</EPOCH>
        <MEAN_MOTION>15.48915330</MEAN_MOTION>
        <ECCENTRICITY>0.0007417</ECCENTRICITY>
        <INCLINATION>51.6432</INCLINATION>
        <RA_OF_ASC_NODE>351.4697</RA_OF_ASC_NODE>
        <ARG_OF_PERICENTER>130.5364</ARG_OF_PERICENTER>
        <MEAN_ANOMALY>329.6482</MEAN_ANOMALY>
      </meanElements>
      <tleParameters>
        <EPHEMERIS_TYPE>0</EPHEMERIS_TYPE>
        <CLASSIFICATION_TYPE>U</CLASSIFICATION_TYPE>
        <NORAD_CAT_ID>25544</NORAD_CAT_ID>
        <ELEMENT_SET_NO>900</ELEMENT_SET_NO>
        <REV_AT_EPOCH>29935</REV_AT_EPOCH>
        <BSTAR>0.0001027</BSTAR>
        <MEAN_MOTION_DOT>0.00016717</MEAN_MOTION_DOT>
        <MEAN_MOTION_DDOT>0</MEAN_MOTION_DDOT>
      </tleParameters>
    </data>
  </segment></body>
</omm></ndm>"""

omm_from_xml = sk.omm_from_text(omm_xml)[0]
p_xml, v_xml = sk.sgp4(omm_from_xml, epoch + sk.duration(minutes=30))
print(f"Position from XML text  (m): {p_xml}")

# Same OMM, same epoch -> identical states from both formats
assert (p_json == p_xml).all() and (v_json == v_xml).all()
print("JSON and XML routes agree.")

# --- CSV text ------------------------------------------------------------
# The same OMM as a CSV table: a header row of OMM keywords and one row per
# object. This is what CelesTrak returns for a GP query with no FORMAT.
omm_csv = (
    "OBJECT_NAME,OBJECT_ID,EPOCH,MEAN_MOTION,ECCENTRICITY,INCLINATION,"
    "RA_OF_ASC_NODE,ARG_OF_PERICENTER,MEAN_ANOMALY,EPHEMERIS_TYPE,"
    "CLASSIFICATION_TYPE,NORAD_CAT_ID,ELEMENT_SET_NO,REV_AT_EPOCH,BSTAR,"
    "MEAN_MOTION_DOT,MEAN_MOTION_DDOT\n"
    "ISS (ZARYA),1998-067A,2021-10-02T14:10:59.999,15.48915330,.0007417,"
    "51.6432,351.4697,130.5364,329.6482,0,U,25544,900,29935,.1027E-3,"
    ".16717E-3,0\n"
)
omm_from_csv = sk.omm_from_text(omm_csv)[0]
p_csv, v_csv = sk.sgp4(omm_from_csv, epoch + sk.duration(minutes=30))
assert (p_csv == p_xml).all() and (v_csv == v_xml).all()
print("CSV route agrees too.")

# --- TLE <-> OMM -----------------------------------------------------------
# An OMM dict converts to a TLE object and back; the TLE lines are the
# classic 69-character form of the same element set.
tle = sk.TLE.from_omm(omm_from_xml)
print("\n".join(tle.to_2line()))
print(json.dumps(tle.to_omm(), indent=1)[:200], "...")


# %% [markdown]
# ## See Also
#
# - [TLEs, SGP4 & OMMs](../../guide/tle/)
# - [TLE & SGP4 reference](../../api/tle/)
# - [Two-Line Element Set tutorial](../two-line-element-set/)
# - [Orbit Ephemeris Message tutorial](../orbit-ephemeris-message/)
