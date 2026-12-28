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
# # Two-Line Element Set
#
# Two-Line Element sets (TLEs) are the most widely used format for distributing satellite orbital data. They encode mean orbital elements designed specifically for use with the SGP4 propagator, and are published by organizations like [CelesTrak](https://celestrak.org) and [Space-Track](https://www.space-track.org).
#
# This tutorial demonstrates:
#
# 1. Loading a TLE and propagating it with SGP4 to get a position and velocity in the **TEME** (True Equator Mean Equinox) frame
# 2. Rotating from TEME to the **ITRF** (Earth-fixed) frame to obtain geodetic coordinates
# 3. Plotting the satellite ground track over multiple orbits
#
# > **Note:** CelesTrak serves no TLE for objects with catalog numbers above 99,999 (everything catalogued since July 2026); load those as OMMs, as the [Orbital Mean-Element Message](../orbital-mean-element-message/) tutorial shows. For a catalog file with a few malformed element sets, pass `on_error="warn"` (one `sk.TLEWarning` per record left out) or `"skip"`. Both are covered in the [TLE guide](../../guide/tle/#loading-tles).

# %% [markdown]
# ## Generate State Vector
#
# We load a TLE for the International Space Station with `sk.TLE.from_lines`. SGP4 outputs position and velocity in the TEME frame, a pseudo-inertial frame that does not account for precession or nutation. To get a location on the Earth's surface, we rotate into the ITRF frame using a quaternion from `satkit.frametransform`, then convert the Cartesian position to geodetic coordinates.
#
# The element set is pinned so that the page is reproducible. To work with the latest one instead, `sk.TLE.from_url` fetches it directly from CelesTrak, with no external HTTP library:
#
# ```python
# url = "https://celestrak.org/NORAD/elements/gp.php?CATNR=25544&FORMAT=TLE"
# iss = sk.TLE.from_url(url)[0]
# ```
#
# CelesTrak throttles repeated identical queries; see [Loading from URLs](../../guide/tle/#loading-from-urls).

# %%
import satkit as sk

# An ISS element set (epoch 26241.65974551 = 2026-08-29).  sk.TLE.from_lines
# returns a list of TLEs, even when the text holds just one; [0] takes it.
ISS_TLE = [
    "ISS (ZARYA)",
    "1 25544U 98067A   26241.65974551  .00005709  00000+0  11198-3 0  9990",
    "2 25544  51.6318 296.4399 0004994  88.0334 272.1226 15.48929126583140",
]
iss = sk.TLE.from_lines(ISS_TLE)[0]

# Evaluate the orbital state 6 hours after the TLE epoch
thetime = iss.epoch + sk.duration(hours=6)

# The state is output in the "TEME" frame, which is an approximate inertial
# frame that does not include precession or nutation
# pTEME is geocentric position in meters
# vTEME is geocentric velocity in meters / second
# for now we will ignore the velocity
pTEME, _vTEME = sk.sgp4(iss, thetime)

# Suppose we want current latitude, longitude, and altitude of satellite:
# we need to rotate into an Earth-fixed frame, the ITRF. We use a "quaternion"
# to represent the rotation. Keyword arguments make the source / destination
# explicit at the first use; subsequent calls in this tutorial use the
# shorter positional form.
pITRF = sk.frametransform.rotation(
    from_frame=sk.frame.TEME, to_frame=sk.frame.ITRF, time=thetime,
) * pTEME

# Now lets make a "ITRFCoord" object to extract geodetic coordinates
coord = sk.itrfcoord(pITRF)

# Get the latitude, longitude, and
# altitude (height above ellipsoid, or hae) of the satellite
print(coord)

# %% [markdown]
# ## Plot Satellite Ground Track
#
# The ground track is the projection of the satellite's orbit onto the Earth's surface. The sinusoidal pattern results from the satellite's inclined orbit combined with the Earth's rotation. The `mean_motion` field in the TLE gives the number of orbits per day, which we use to compute the total time span for 5 complete orbits.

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

# Start the ground-track plot at the TLE epoch
thetime = iss.epoch

# plot for 5 orbits.  The mean motion in the TLE is number of orbits in a day
timearr = np.array([thetime + sk.duration(days=x) for x in np.linspace(0, 5/iss.mean_motion, 1000)])

# Get position in the TEME frame
pTEME, _vTEME = sk.sgp4(iss, timearr)
qarr = sk.frametransform.rotation(sk.frame.TEME, sk.frame.ITRF, timearr)
pITRF = np.array([q * p for q, p in zip(qarr, pTEME)])
coord = [sk.itrfcoord(p) for p in pITRF]
lat, lon, alt = zip(*[(c.latitude_deg, c.longitude_deg, c.altitude) for c in coord])

fig, ax = plt.subplots(figsize=(10, 5), subplot_kw={"projection": ccrs.PlateCarree()})
ax.add_feature(cfeature.LAND, facecolor="lightgray")
ax.add_feature(cfeature.BORDERS, linewidth=0.5)
ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
# Break line at date line crossings
lon_arr, lat_arr = np.array(lon), np.array(lat)
breaks = np.where(np.abs(np.diff(lon_arr)) > 180)[0] + 1
lon_segs = np.split(lon_arr, breaks)
lat_segs = np.split(lat_arr, breaks)
for lo, la in zip(lon_segs, lat_segs):
    ax.plot(lo, la, linewidth=1, color="C0", transform=ccrs.PlateCarree())
ax.set_title("Ground Track")
ax.set_global()
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot([t.to_datetime() for t in timearr], np.array(alt)/1e3)
ax.set_xlabel("Time")
ax.set_ylabel("Altitude (km)")
ax.set_title("Altitude vs Time")
fig.autofmt_xdate()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## See Also
#
# - [TLEs, SGP4 & OMMs](../../guide/tle/)
# - [TLE & SGP4 reference](../../api/tle/)
# - [Orbital Mean-Element Message tutorial](../orbital-mean-element-message/)
# - [TLE Fitting tutorial](../tle-fitting/)
# - [Satellite Ground Contacts tutorial](../satellite-ground-contacts/)
