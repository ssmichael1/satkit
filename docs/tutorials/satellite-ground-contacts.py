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
# # Satellite Ground Contacts
#
# This tutorial computes communication contact intervals between a satellite and a set of ground stations over a single day.
#
# A satellite is "in view" of a ground station when it rises above a minimum elevation angle (here, 5 degrees). For each second of the day, we compute the satellite's position relative to each ground station in the North-East-Down (NED) frame, determine the elevation angle, and identify contiguous time intervals where the satellite is visible.
#
# The example uses the Landsat-7 satellite and three ground stations: Svalbard, Alice Springs, and Sioux Falls.
#
# Sampling every second is the simplest approach, not the fastest: it costs 86,400 SGP4 evaluations and frame rotations, which takes well under a second here, and places the start and end of each contact to within one second. A coarser grid with interpolation of the elevation near the threshold does the same job for longer spans or many satellites.

# %% [markdown]
# ## Compute Satellite Positions
#
# Propagate the TLE with SGP4 to get TEME positions at every second of the day, then rotate to the ITRF (Earth-fixed) frame. Define the ground stations by their geodetic coordinates.

# %%
import satkit as sk
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

if Path("../satkit.mplstyle").is_file():
    import scienceplots  # register the documentation styles
    plt.style.use(["science", "no-latex", "../satkit.mplstyle"])
# %config InlineBackend.figure_formats = ['svg']
from datetime import datetime, timedelta, timezone

# The TLE for landsat-7
tle_lines = [
    "0 LANDSAT-7",
    "1 25682U 99020A   24099.90566066  .00000551  00000-0  12253-3 0  9992",
    "2 25682  97.8952 129.9471 0001421 108.5441  14.5268 14.60548156329087",
]
landsat7 = sk.TLE.from_lines(tle_lines)[0]

# The minimum elevation for a contact
min_elevation_deg = 5


# The date to compute ground contacts: April 9, 2024
# (UTC: a datetime with no time zone would be read as local time)
date = datetime(2024, 4, 9, tzinfo=timezone.utc)
# Any array of times representing every second of the day
time_array = np.array([date + timedelta(seconds=x) for x in range(86400)])

# Get satellite positions in TEME frame (pseudo-inertial) via SGP4
pTEME, _vTEME = sk.sgp4(landsat7, time_array)

# Get ITRF coordinates (Earth-Fixed) by rotating the position in the TEME frame
# to ITRF frame using the frametransform module
pITRF = np.array(
    [q * x for q, x in zip(sk.frametransform.rotation(sk.frame.TEME, sk.frame.ITRF, time_array), pTEME)]
)

# Setup some ground stations
ground_stations = [
    {"name": "Svalbard", "lat": 78.2232, "lon": 15.6267, "alt": 0},
    {"name": "Alice Springs", "lat": -23.6980, "lon": 133.8807, "alt": 0},
    {"name": "Sioux Falls", "lat": 43.5446, "lon": -96.7311, "alt": 0},
]


# %% [markdown]
# ## Contact Detection Algorithm
#
# For each ground station, the algorithm:
#
# 1. Computes the satellite position in the station's **North-East-Down (NED)** frame by subtracting the station position and rotating with `qned2itrf`
# 2. Computes **elevation** as the arcsine of the upward (-Down) component of the normalized NED vector
# 3. Finds all times where elevation exceeds the minimum threshold
# 4. Groups consecutive qualifying indices into individual contact intervals
# 5. For each contact, records the start/end times, duration, range, elevation, and heading

# %%
def calc_contacts(ground_station, pITRF, time_array):
    """
    Compute contact times for a single ground station given satellite position in Earth-fixed frame
    """

    # Create an "itrfcoord" object for the ground station
    coord = sk.itrfcoord(
        latitude_deg=ground_station["lat"],
        longitude_deg=ground_station["lon"],
        altitude=ground_station["alt"],
    )

    # Get the North-East-Down coordinates of the satellite relative to the ground station
    # at all times by taking the difference between the satellite position and the ground
    # coordinates, then rotating to the "North-East-Down" frame relative to the ground station
    pNED = np.array([coord.qned2itrf.conj() * (x - coord.vector) for x in pITRF])

    # Normalize the NED coordinates
    pNED_hat = pNED / np.linalg.norm(pNED, axis=1)[:, None]

    # Find the elevation from the ground station at all times
    # This is the arcsine of the "up" portion of the NED-hat vector
    elevation_deg = np.degrees(np.arcsin(-pNED_hat[:, 2]))

    # We can see ground station when elevation is greater than min_elevation_deg
    inview_idx = np.argwhere(elevation_deg > min_elevation_deg).flatten().astype(int)

    # split indices into groups of consecutive indices
    # This indicates contiguous contacts
    inview_idx = np.split(inview_idx, np.where(np.diff(inview_idx) != 1)[0] + 1)

    def get_single_contacts(inview_idx):
        for cidx in inview_idx:
            # cidx are indices to the time array for this contact

            # the North-East-Down position of the satellite relative to
            # ground station over the single contact
            cpNED = pNED[cidx, :]

            # Compute the range in meters
            range = np.linalg.norm(cpNED, axis=1)

            # elevation in degrees over the contact
            contact_elevation_deg = elevation_deg[cidx]

            # Heading clockwise from North is arctangent of east/north'
            heading_deg = np.degrees(np.arctan2(cpNED[:, 1], cpNED[:, 0]))

            # Yield a dictionary describing the results
            yield {
                "groundstation": ground_station["name"],
                "timearr": time_array[cidx],
                "range_km": range * 1.0e-3,
                "elevation_deg": contact_elevation_deg,
                "heading_deg": heading_deg,
                "start": time_array[cidx[0]],
                "end": time_array[cidx[-1]],
                "max_elevation_deg": np.max(contact_elevation_deg),
                "duration": time_array[cidx[-1]] - time_array[cidx[0]],
            }

    return list(get_single_contacts(inview_idx))


# Calculate all the contacts
contacts = [calc_contacts(g, pITRF, time_array) for g in ground_stations]

# Flatten contacts into 1D list
contacts = [item for sublist in contacts for item in sublist]

# %% [markdown]
# ## Contact Summary
#
# Display all contacts for the day sorted by start time. Higher maximum elevation generally corresponds to better signal quality.

# %%
# Convert to pandas dataframe for nice table display

import pandas as pd

data = pd.DataFrame(contacts)
data.sort_values(by="start", inplace=True)
data.reset_index(drop=True, inplace=True)
# Get nicer column names for display
data.rename(
    columns={
        "max_elevation_deg": "Max Elevation (deg)",
        "duration": "Duration (s)",
        "start": "Start (UTC)",
        "end": "End (UTC)",
        "groundstation": "Ground Station",
    },
    inplace=True,
)
data.style.hide(
    subset=["timearr", "range_km", "elevation_deg", "heading_deg"], axis=1
).format(
    {
        "Max Elevation (deg)": "{:.1f}",
        "Start (UTC)": lambda x: x.strftime("%H:%M:%S"),
        "End (UTC)": lambda x: x.strftime("%H:%M:%S"),
        "Duration (s)": lambda x: x.seconds,
    }
)


# %% [markdown]
# ## Contact Detail
#
# Plot the range, elevation, and heading over time for an individual contact pass.

# %%
# Plot one of the contacts
contact = data.iloc[5]

fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)

axes[0].plot(contact["timearr"], contact["range_km"])
axes[0].set_ylabel("Range (km)")
axes[0].set_title(f"Landsat 7 to {contact['Ground Station']} on {contact['Start (UTC)']}")

axes[1].plot(contact["timearr"], contact["elevation_deg"])
axes[1].set_ylabel("Elevation (deg)")

axes[2].plot(contact["timearr"], contact["heading_deg"])
axes[2].set_ylabel("Heading (deg)")
axes[2].set_xlabel("Time")

fig.autofmt_xdate()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## See Also
#
# - [`itrfcoord` reference](../../api/itrfcoord/)
# - [TLE & SGP4 reference](../../api/tle/)
# - [Geodetic Coordinates tutorial](../geodetic-coordinates/)
# - [Two-Line Element Set tutorial](../two-line-element-set/)
