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
# # Coordinate Frames
#
# Satellite astrodynamics requires working in several coordinate reference frames, each designed for a different purpose. This tutorial describes the frames `satkit` supports and how to rotate vectors between them.
#
# > This tutorial is about the **frames themselves** — their definitions and the rotations between them. For working with a specific *point* on Earth's surface (geodetic lat / lon / altitude, local ENU / NED tangent planes, geodesic distances), see the [Geodetic Coordinates](../geodetic-coordinates/) tutorial, which describes the `itrfcoord` data type.
#
# ## The frames
#
# `satkit` frames fall into two groups, distinguished by what their orientation depends on.
#
# ### Earth and celestial frames
#
# Frames whose orientation depends only on **time**. All are Earth-centered except ICRF, whose origin is the solar-system barycenter. `satkit` frame transforms are pure rotations and never shift the origin, so a GCRF ↔ ICRF rotation is the identity: it changes the frame label, not the vector.
#
# | Frame | Rotates with Earth? | Axes defined by | Typical use |
# |---|---|---|---|
# | **GCRF** | No | Distant quasars (measured by VLBI); origin at Earth's center of mass | Orbit propagation, dynamics, conjunction analysis |
# | **ICRF** | No | Same axes as GCRF; origin at the solar-system barycenter | Planetary ephemerides (`jplephem.barycentric_pos`) |
# | **EME2000** (= J2000) | No | Mean equator and equinox of J2000.0; a constant frame-bias rotation (≈ 23 mas) from GCRF | Legacy J2000 ephemerides and state vectors |
# | **TEME** | No | True equator and mean equinox *of date* (drifts slowly with precession / nutation) | SGP4 / TLE output |
# | **CIRS** | No | IERS 2010 intermediate frame: GCRF with precession and nutation applied | Step in the GCRF ↔ ITRF reduction |
# | **TIRS** | Yes | CIRS rotated by the Earth rotation angle | Step in the GCRF ↔ ITRF reduction |
# | **ITRF** | Yes | Earth's crust (geodetic station network) | Ground stations, GPS coordinates, geodetic lat / lon / alt |
#
# Most users need only three of these: **GCRF** for dynamics, **ITRF** for anything tied to the ground, and **TEME** because that is where SGP4 output lives. SGP4 positions must be rotated out of TEME before they can be compared with GCRF or ITRF data. How GCRF and ITRF are realized — and how they relate to the ICRS / ITRS reference *systems* — is covered in the next section.
#
# > `satkit`'s EME2000 is the IERS constant frame bias (as in SOFA and Orekit). Some tools use "J2000" for an FK5 realization instead — e.g. GMAT's `EarthMJ2000Eq` — which drifts away from it by tens of milliarcseconds. To compare against GMAT, use GCRF against `EarthICRF`.
#
# ### Satellite frames
#
# Frames centered on the satellite, whose axes depend on the satellite's **position and velocity** as well as time.
#
# | Frame | Axes | Exactly aligned with | Typical use |
# |---|---|---|---|
# | **RTN** (= RSW = RIC) | $\hat{R} = \hat{r}$, $\hat{T} = \hat{N} \times \hat{R}$, $\hat{N} = \hat{h}$ | Position | Covariance exchange (CCSDS OEM / CDM), relative motion |
# | **NTW** | $\hat{N} = \hat{T} \times \hat{W}$, $\hat{T} = \hat{v}$, $\hat{W} = \hat{h}$ | Velocity | Prograde / retrograde burns, along-velocity uncertainty |
# | **LVLH** | $\hat{x} = \hat{T}_{RTN}$, $\hat{y} = -\hat{h}$, $\hat{z} = -\hat{r}$ | Position (RTN relabeled) | Porting GN&C code written in LVLH |
#
# Here $\hat{h} = (\mathbf{r} \times \mathbf{v}) / |\mathbf{r} \times \mathbf{v}|$ is the orbit normal. A set of axes can be tied exactly to the position or to the velocity, but not both: the two differ by the flight-path angle $\gamma$, which is zero only on a circular orbit. See [Maneuver Coordinate Frames](../../guide/maneuver_frames/) for a detailed comparison.
#
# ## How are GCRF and ITRF actually defined?
#
# GCRF and ITRF are **realizations** of the *International Celestial Reference System* (ICRS) and the *International Terrestrial Reference System* (ITRS) respectively. A reference *system* is a mathematical definition (origin, axis orientation, time scale); a reference *frame* is a concrete realization built from a set of physically-measured fiducial points. The distinction matters because the frames drift slightly over time as new measurements refine the positions of the fiducial points.
#
# ### GCRF / GCRS — fixed to distant quasars
#
# The **GCRS** (Geocentric Celestial Reference System) is a non-rotating, kinematically non-rotating, Earth-centered inertial system. Its axes are fixed with respect to **extragalactic radio sources** — mostly distant quasars — whose positions are measured by **Very Long Baseline Interferometry (VLBI)** using a globally distributed network of radio telescopes.
#
# The practical realization is the **ICRF** (International Celestial Reference Frame), currently ICRF3 (adopted by the IAU in 2018; [Charlot et al. 2020](../../guide/references/#charlot2020)), which is a catalog of ~4500 radio-source positions measured to milliarcsecond accuracy. GCRS/GCRF axes are aligned with these quasars — effectively "fixed stars at infinity" — and because quasars are billions of light-years away, they exhibit no detectable proper motion over human timescales. This gives GCRF the closest thing to a truly inertial reference that exists.
#
# The GCRS origin is the **geocenter** (Earth's center of mass), with the standard relativistic metric of general relativity in effect. The "geocentric" qualifier distinguishes it from the **BCRF** (Barycentric Celestial Reference Frame) whose origin is the solar system barycenter.
#
# ### ITRF / ITRS — fixed to Earth's crust
#
# The **ITRS** (International Terrestrial Reference System) is a rotating, Earth-centered, Earth-fixed system. Its axes are fixed to points *on the Earth's surface* — specifically, to a globally distributed network of **geodetic tracking stations** whose positions and velocities are continuously measured by four space-geodetic techniques:
#
# - **GNSS** (GPS, GLONASS, Galileo, BeiDou) — ~500 stations
# - **VLBI** (the same radio telescopes that define ICRF) — several dozen
# - **SLR** (Satellite Laser Ranging) — a few dozen
# - **DORIS** (Doppler orbit determination from a French radio-beacon network) — ~60 stations
#
# The **ITRF** (the realization of ITRS) is computed by the IERS by combining observations from all four techniques, solving for station positions and velocities that best fit the data. Successive realizations (ITRF2000, ITRF2008, ITRF2014, ITRF2020 — [Altamimi et al. 2023](../../guide/references/#altamimi2023) — ...) refine the frame as more data accumulates. Station velocities are included because continental plates move at centimeters per year, so the "Earth-fixed" frame is only fixed on the scale of decades.
#
# `satkit` does not distinguish between realizations. `frame.ITRF` and `itrfcoord` mean whichever realization your inputs are in: the Earth orientation file is tied to the current one, and station coordinates or orbit products carry the one they were published in. No transformation between realizations is applied, and an `itrfcoord` has no epoch or velocity, so plate motion is not modelled either. Successive realizations differ by a few centimeters at most (ITRF2000 to ITRF2020) and by millimeters between recent ones, which is below the accuracy of most uses of the library; it matters only when comparing against centimeter-level products, such as precise GNSS orbits, published in different realizations or at different epochs.
#
# Key points:
#
# - **Origin**: Earth's center of mass (geocenter), determined from satellite tracking.
# - **Orientation**: Aligned with Earth's crust such that the time-averaged "horizontal" tectonic motion over the whole globe is zero (the "no-net-rotation" condition).
# - **Z-axis**: The IERS Reference Pole, close to the mean Earth rotation axis (polar motion offsets are at the 0.3 arcsecond level).
# - **X-axis**: Through the IERS Reference Meridian, close to the historical Greenwich meridian (but ~5 m off, because the IRM is defined from VLBI/GPS-computed station positions, not the brass strip at Greenwich).
#
# ### Why two frames? Why the transform matters
#
# The Earth rotates approximately once per sidereal day relative to GCRF, so a point fixed in ITRF (say, a GPS station) traces out a nearly-circular path in GCRF. Converting between the two requires accounting for:
#
# 1. **Polar motion** — the ~10 meter wobble of the Earth rotation axis relative to the crust (Chandler wobble, annual term, drift)
# 2. **Earth rotation** — the ~15°/hr daily rotation, parameterized by the Earth Rotation Angle (ERA) or GAST, with small corrections from **UT1−UTC** (the Earth rotates at slightly non-constant speed due to atmospheric angular momentum, ocean tides, etc.)
# 3. **Precession and nutation** — the ~26,000-year wobble of Earth's rotation axis due to Sun/Moon torques, plus ~18.6-year and smaller nutation terms
#
# The reduction that combines them is Chapter 5 of the IERS Conventions (2010) ([Petit & Luzum 2010](../../guide/references/#petit2010)). All three effects are measured continuously by IERS and published as **Earth Orientation Parameters** (EOP): polar motion (xp, yp), UT1−UTC, and nutation corrections (dX, dY). satkit downloads EOP automatically via `sk.utils.update_datafiles()` and applies them in the full ITRF↔GCRF transforms.

# %%
import ssl, certifi
# Point urllib at certifi's CA bundle so cartopy can download Natural Earth
# shapefiles over HTTPS without hitting macOS's stricter cert store.
ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())

import satkit as sk
import numpy as np
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401
plt.style.use(["science", "no-latex", "../satkit.mplstyle"])
# %config InlineBackend.figure_formats = ['svg']

import warnings
warnings.filterwarnings("ignore", "Downloading")

# %% [markdown]
# ## Basic Frame Rotations
#
# The `satkit.frametransform.rotation(from_frame, to_frame, t)` dispatch function returns the quaternion rotating a vector from `from_frame` to `to_frame` at time `t` (scalar or array). The supported frames are `ITRF`, `GCRF`, `TEME`, `EME2000`, `ICRF`, `TIRS`, and `CIRS`.
#
# A companion `rotation_approx(...)` uses the approximate reduction (~1 arcsec; see *Approximate vs Full IERS 2010 Reduction* below) for the inertial cluster plus ITRF. For state vectors (pos + vel) — which require the Earth-rotation sweep term — use `transform_state` / `transform_state_approx`.
#
# The per-pair functions are also available when the source / destination pair is fixed:
#
# | Function | Equivalent to |
# |---|---|
# | `qitrf2gcrf(t)` | `rotation(ITRF, GCRF, t)` (full IERS 2010) |
# | `qgcrf2itrf(t)` | `rotation(GCRF, ITRF, t)` |
# | `qitrf2gcrf_approx(t)` | `rotation_approx(ITRF, GCRF, t)` (~1 arcsec) |
# | `qgcrf2itrf_approx(t)` | `rotation_approx(GCRF, ITRF, t)` |
# | `qteme2gcrf(t)` | `rotation_approx(TEME, GCRF, t)` — **approximate** (0.55″ max, ~19 m at LEO); the full reduction is `rotation(TEME, GCRF, t)` |
# | `qteme2itrf(t)` | `rotation(TEME, ITRF, t)` and `rotation_approx(TEME, ITRF, t)` (exact: no approximation is involved) |
#
# Let's start with a concrete example: rotating a ground station's ITRF position into the GCRF inertial frame.

# %%
# Define a ground station using geodetic coordinates
station = sk.itrfcoord(latitude_deg=42.0, longitude_deg=-71.0, altitude=100)
print(f'Station ITRF position: {station}')
print(f'ITRF Cartesian vector (m): {station.vector}')

# Pick a specific time
t = sk.time(2024, 6, 15, 12, 0, 0)

# Get the ITRF -> GCRF rotation quaternion at this time.
# Keyword arguments at the first call make the direction explicit;
# subsequent calls in this tutorial use the shorter positional form.
# (Equivalently, sk.frametransform.qitrf2gcrf(t) for the direct per-pair call.)
q = sk.frametransform.rotation(from_frame=sk.frame.ITRF, to_frame=sk.frame.GCRF, time=t)

# Rotate the ITRF position vector to GCRF
pos_gcrf = q * station.vector
print(f'\nGCRF position at {t}: {pos_gcrf}')
print(f'Position magnitude: {np.linalg.norm(pos_gcrf):.1f} m (unchanged by rotation)')


# %% [markdown]
# Note that the magnitude of the position vector is preserved -- quaternion rotations are rigid-body rotations.
#
# The inverse rotation (GCRF back to ITRF) should recover the original vector:

# %%
# Rotate back from GCRF to ITRF
q_inv = sk.frametransform.rotation(sk.frame.GCRF, sk.frame.ITRF, t)
pos_roundtrip = q_inv * pos_gcrf

print(f'Original ITRF vector:    {station.vector}')
print(f'Round-trip ITRF vector:  {pos_roundtrip}')
print(f'Difference (m):         {np.linalg.norm(pos_roundtrip - station.vector):.2e}')


# %% [markdown]
# ## Approximate vs Full IERS 2010 Reduction
#
# The full IERS 2010 ITRF↔GCRF rotation accounts for precession, nutation, Earth-rotation angle, and polar motion using the complete IERS conventions. The dominant cost is the **Celestial Intermediate Pole (CIP) series**: to place the pole, `satkit` evaluates roughly **2,900 trigonometric terms** — about **1,600** for the CIP *X* coordinate, **1,275** for *Y*, and **67** for the CIO locator *s* ([Petit & Luzum 2010](../../guide/references/#petit2010), Tables 5.2a / 5.2b / 5.2d; the IAU 2000A nutation of [Mathews et al. 2002](../../guide/references/#mathews2002) with the IAU 2006 precession, [Wallace & Capitaine 2006](../../guide/references/#wallace2006)) — each a sine/cosine of a distinct integer combination of the 14 fundamental (Delaunay + planetary) arguments. On top of that it interpolates the daily Earth-orientation parameters (polar motion `xp`/`yp`, nutation corrections `dX`/`dY`) and applies them.
#
# The `_approx` variants (`rotation_approx`, `qgcrf2itrf_approx`, …) use an approximate reduction after [Vallado 2013](../../guide/references/#vallado2013), §3.7.3: GAST from the IAU 1982 GMST plus a **two-term** equation of the equinoxes (good to ~0.6″), a **two-term** nutation (the leading terms of the 1980 IAU series, [Seidelmann 1982](../../guide/references/#seidelmann1982); good to ~0.9″), the IAU 2006 precession *without* the 23 mas frame bias, and **no** polar-motion / EOP correction (up to 0.6″). It is often called "IAU-76/FK5", but it is neither the IAU 1976 precession nor the full 106-term 1980 nutation series. Skipping the ~2,900-term CIP series *and* the EOP interpolation is what makes it fast — typically **one to two orders of magnitude** faster than the full reduction (measured in the cell below) — for a cost of about **1 arcsecond** of accuracy.
#
# The plot below shows that angular error over several decades; the cell after it measures the speed difference directly on this machine.
#

# %%
# Compare full and approximate ITRF -> GCRF rotation over a span of years.
# The dispatch API accepts an array of times directly and returns a list
# of quaternions — same shape as the per-pair functions.
import math as m

start = sk.time(2000, 1, 1)
# Stop at the last entry of the loaded EOP table (observed values plus the
# IERS predictions, about six months ahead). Beyond it satkit holds the
# last EOP values constant and prints a one-time warning.
_, _, end = sk.frametransform.eop_coverage()
duration = end - start
timearray = np.array([start + sk.duration.from_days(x)
                      for x in np.linspace(0, duration.days, 4000)])

qexact = sk.frametransform.rotation(sk.frame.GCRF, sk.frame.ITRF, timearray)
qapprox = sk.frametransform.rotation_approx(sk.frame.GCRF, sk.frame.ITRF, timearray)
qdiff = [q1 * q2.conjugate() for q1, q2 in zip(qexact, qapprox)]
theta_arcsec = np.array([min(q.angle, 2 * m.pi - q.angle) for q in qdiff]) * 180.0 / m.pi * 3600

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot([t.to_datetime() for t in timearray], theta_arcsec, "k-", linewidth=1)
ax.set_xlabel("Year")
ax.set_ylabel("Angular error [arcsec]")
ax.set_title("Approximate vs Full ITRF to GCRF Rotation")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print(f'Peak error over {start.to_datetime().year}-{end.to_datetime().year}: '
      f'{theta_arcsec.max():.3f} arcsec')


# %%
# Measure the speed difference. The approximate reduction skips the
# ~2,900-term CIP series and the daily EOP interpolation.
import time

t_single = sk.time(2024, 6, 15, 12, 0, 0)
N = 5000

# Warm up first so the one-time lazy load of the IERS tables isn't timed.
sk.frametransform.qgcrf2itrf(t_single)
sk.frametransform.qgcrf2itrf_approx(t_single)

t0 = time.perf_counter()
for _ in range(N):
    sk.frametransform.qgcrf2itrf(t_single)
t_exact = (time.perf_counter() - t0) / N

t0 = time.perf_counter()
for _ in range(N):
    sk.frametransform.qgcrf2itrf_approx(t_single)
t_approx = (time.perf_counter() - t0) / N

print(f"Full IERS 2010 : {t_exact * 1e6:6.2f} us/call")
print(f"Approx (FK5)   : {t_approx * 1e6:6.2f} us/call")
print(f"Speedup        : {t_exact / t_approx:5.0f}x faster")


# %% [markdown]
# The error stays at the arcsecond level, which is more than sufficient for ground-track plotting, pass prediction, and other applications that do not require sub-arcsecond accuracy. For high-precision orbit determination, use the full reduction.
#

# %% [markdown]
# ## Earth Orientation: Polar Motion
#
# Two of the ingredients of the full reduction can be plotted directly. The Earth's rotational axis wobbles slightly relative to its crust, a phenomenon known as polar motion. The plot below shows the x and y components of polar motion (in arcseconds) over several decades. The dominant signal is the ~14-month Chandler wobble superimposed on an annual cycle, with a slow secular drift.

# %%
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401
plt.style.use(["science", "no-latex", "../satkit.mplstyle"])
# %config InlineBackend.figure_formats = ['svg']
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.dates as mdates
import numpy as np
import satkit as sk
import math as m

start = sk.time(2023, 1, 1)
# The IERS EOP table (finals2000A.all) starts on 1973-01-02
end = sk.time(1973, 1, 2)
duration = end - start
timearray = np.array([start + sk.duration(days=x) for x in np.linspace(0, duration.days, 4000)])

dut1, xp, yp, lod, dX, dY = zip(*[sk.frametransform.earth_orientation_params(t) for t in timearray])
fig = plt.figure(figsize=(8, 7))
ax = fig.add_subplot(111, projection="3d")
dates_num = mdates.date2num([t.to_datetime() for t in timearray])
ax.plot(list(xp), list(yp), dates_num, linewidth=0.5)
ax.set_xlabel("X [arcsec]")
ax.set_ylabel("Y [arcsec]")
ax.set_zlabel("Year")
ax.set_title("Polar Motion")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Earth Orientation: Precession and Nutation
#
# Precession and nutation describe the long-term and short-term wobble of the Earth's rotational axis in inertial space. This is captured by the rotation between the GCRS (Geocentric Celestial Reference System) and CIRS (Celestial Intermediate Reference System) frames. The plot shows the nutation components (with the linear precession trend removed from x) over a 20-year period; the dominant ~18.6-year and semi-annual periods are clearly visible.

# %%
import satkit as sk
import numpy as np
import math as m
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401
plt.style.use(["science", "no-latex", "../satkit.mplstyle"])
# %config InlineBackend.figure_formats = ['svg']
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.dates as mdates

# Precession / Nutation is the difference between the IERS 2010 GCRS frame and the CIRS frame
start = sk.time(2000, 1, 1)
end = sk.time(2020, 1, 1)
duration = end - start
N = 1000
timearray = np.array([start + sk.duration(days=x) for x in np.linspace(0, duration.days, N)])
qarray = np.array([sk.frametransform.qcirs2gcrf(t) for t in timearray])
theta = np.fromiter((q.angle for q in qarray), float)
rots = np.array([q * np.array([0.0, 0.0, 1.0]) for q in qarray])
pline = np.linspace(0,1,N)
pv = np.polyfit(pline, rots[:,0], 1)
rx0 =rots[:,0] - np.polyval(pv, pline)

rad2asec = 180.0/m.pi * 3600
fig = plt.figure(figsize=(8, 7))
ax = fig.add_subplot(111, projection="3d")
dates_num = mdates.date2num([t.to_datetime() for t in timearray])
ax.plot(rx0*rad2asec, rots[:,1]*rad2asec, dates_num, "k-", linewidth=0.5)
ax.set_xlabel("X [arcsec]")
ax.set_ylabel("Y [arcsec]")
ax.set_zlabel("Year")
ax.set_title("Precession / Nutation")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## TEME: the SGP4 output frame
#
# The SGP4 propagator outputs position and velocity in **TEME** (True Equator, Mean Equinox of date). TEME is not part of the IERS 2010 conventions — it is a historical frame specific to the SGP4 mathematical model — but because SGP4 + TLEs are the most widely distributed source of satellite ephemerides, every astrodynamics library has to handle it.
#
# ### Where the name comes from
#
# "True Equator, Mean Equinox" describes a deliberate half-and-half construction:
#
# - **True equator of date** — the xy-plane is the Earth's *true* (instantaneous) equatorial plane at the epoch, accounting for both precession *and* nutation. The z-axis is the true celestial pole at that instant.
# - **Mean equinox of date** — the x-axis points towards the *mean* vernal equinox, i.e., the intersection of the mean ecliptic with the mean equator, including precession but **without** the nutation-in-longitude correction that would shift it to the true equinox.
#
# The mismatch between "true equator" and "mean equinox" is intentional. SGP4 was developed at NORAD in the 1960s-70s when computing the full nutation series on-orbit was expensive; TEME pins the pole with the full nutation model but skirts the more expensive nutation-in-longitude term for the equinox. The residual rotation between TEME and the true-equator true-equinox frame (TOD) is a single small rotation about the z-axis — the **equation of the equinoxes** — which is a well-known small quantity (bounded by about ±1.2 arcseconds).
#
# ### Why TEME is awkward
#
# Three practical points about TEME:
#
# - **It is not uniquely defined.** Vallado, Crawford, Hujsak & Kelso's "Revisiting Spacetrack Report #3" (AIAA 2006) showed that multiple slightly different "TEME" conventions were in use — differing by how the equation of the equinoxes was computed and by which nutation series was applied. Older Spacetrack Report #3 code uses a truncated 1980 IAU nutation series; modern SGP4 implementations use a consistent variant. `satkit` follows Vallado's reference formulation.
# - **TLE epoch time is UTC, but TEME is a quasi-inertial frame of that instant.** The frame's orientation is time-dependent because precession and nutation move the pole and equinox. Rotations from TEME must be evaluated *at the TLE epoch* (or the propagation time, for sub-epoch queries), not at a fixed reference date.
# - **TEME positions cannot be compared directly to anything.** TLE-derived positions must be rotated to GCRF (for inertial comparisons, catalog cross-match, conjunction analysis) or to ITRF (for ground tracks, visibility, geodetic sub-satellite points) before use. Error from skipping this step is typically ~km-level — small enough to look plausible, large enough to corrupt any quantitative comparison.
#
# ### The `satkit` API
#
# `satkit` provides two direct TEME rotations:
#
# | Function | Rotation | Notes |
# |---|---|---|
# | `qteme2gcrf(t)` | TEME → GCRF | **Approximate** (= `rotation_approx(TEME, GCRF, t)`): GMST82 to the pseudo-Earth-fixed frame, then the approximate reduction (two-term nutation and equation of the equinoxes, IAU 2006 precession, no frame bias, no polar motion). 0.55″ max against the full IERS 2010 reduction (~19 m at LEO, ~110 m at GEO); use `rotation(TEME, GCRF, t)` for the full reduction |
# | `qteme2itrf(t)` | TEME → ITRF | GMST82 (Earth rotation) followed by polar motion; no precession or nutation, so exact to the model |
#
# Both accept scalar times or arrays. The inverse rotations are available via the quaternion conjugate (`q.conjugate()`).
#
# ### Reference
#
# - [Vallado, D. A., Crawford, P., Hujsak, R., and Kelso, T. S. (2006)](../../guide/references/#vallado2006), "Revisiting Spacetrack Report #3," AIAA 2006-6753, <https://doi.org/10.2514/6.2006-6753> — the canonical treatment of SGP4 and TEME.
#
# Below, we propagate the ISS using SGP4 and convert the results to both GCRF and ITRF.

# %%
# ISS TLE (example epoch)
line1 = '1 25544U 98067A   24167.50000000  .00016717  00000-0  10270-3 0  9002'
line2 = '2 25544  51.6400 200.0000 0001000  90.0000 270.0000 15.49000000400000'
tle = sk.TLE.from_lines([line1, line2])[0]
print(f'TLE epoch: {tle.epoch}')

# Propagate at a single time near epoch
t = tle.epoch
pos_teme, vel_teme = sk.sgp4(tle, t)
print(f'\nTEME position (m): {pos_teme}')
print(f'TEME velocity (m/s): {vel_teme}')


# %%
# Rotate TEME position and velocity to GCRF
# (equivalently, sk.frametransform.rotation(sk.frame.TEME, sk.frame.GCRF, t))
q_teme2gcrf = sk.frametransform.qteme2gcrf(t)
pos_gcrf = q_teme2gcrf * pos_teme
vel_gcrf = q_teme2gcrf * vel_teme
print(f'GCRF position (m):   {pos_gcrf}')
print(f'GCRF velocity (m/s): {vel_gcrf}')

# Rotate TEME position to ITRF. At this point we have a Cartesian
# (X, Y, Z) vector in the Earth-fixed frame — the three numbers describe
# where the satellite is relative to Earth's centre, with +X through the
# Greenwich meridian and +Z along the rotation axis.
q_teme2itrf = sk.frametransform.qteme2itrf(t)
pos_itrf = q_teme2itrf * pos_teme
print(f'\nITRF Cartesian (m):  {pos_itrf}')

# `sk.itrfcoord` wraps the ITRF Cartesian vector and exposes geodetic
# coordinates. The distinction matters:
#
#   * Cartesian  — (X, Y, Z) in meters, Earth-fixed. What the rotation
#                  actually gives us. Simple and unambiguous but not how
#                  humans think about "where on Earth".
#
#   * Geodetic   — (latitude, longitude, altitude) on the WGS-84
#                  reference ellipsoid. Latitude is the angle between
#                  the *ellipsoid normal* and the equatorial plane
#                  (NOT the angle from the centre, which would be
#                  "geocentric latitude"). Altitude is the perpendicular
#                  distance above the ellipsoid surface. This is the
#                  convention used by GPS, almost all maps, and by
#                  aviation / surveying standards.
#
# `sk.itrfcoord(pos_itrf)` auto-detects that it was given a 3-vector and
# converts Cartesian → geodetic using the WGS-84 ellipsoid parameters.
subsatpoint = sk.itrfcoord(pos_itrf)
print(f'Sub-satellite point: {subsatpoint}')
print(f'  latitude:  {subsatpoint.latitude_deg:+8.4f}° (geodetic, WGS-84)')
print(f'  longitude: {subsatpoint.longitude_deg:+8.4f}°')
print(f'  altitude:  {subsatpoint.altitude / 1e3:.2f} km above WGS-84 ellipsoid')

# %%
# Propagate over one full orbit and plot the ground track
import cartopy.crs as ccrs
import cartopy.feature as cfeature

period_minutes = 1440 / tle.mean_motion  # period in minutes
prop_minutes = np.linspace(0, period_minutes, 500)
prop_times = [tle.epoch + sk.duration.from_minutes(float(m)) for m in prop_minutes]

# TEME (SGP4 output) -> ITRF Cartesian -> WGS-84 geodetic (lat, lon)
lats = []
lons = []
for t in prop_times:
    pos_teme, _ = sk.sgp4(tle, t)
    pos_itrf = sk.frametransform.rotation(sk.frame.TEME, sk.frame.ITRF, t) * pos_teme
    coord = sk.itrfcoord(pos_itrf)  # Cartesian -> geodetic via WGS-84
    lats.append(coord.latitude_deg)
    lons.append(coord.longitude_deg)

lon_arr = np.array(lons)
lat_arr = np.array(lats)

# Break the ground track at date-line crossings so matplotlib doesn't
# draw a long horizontal line across the map when the satellite wraps
# from +180 deg to -180 deg.
breaks = np.where(np.abs(np.diff(lon_arr)) > 180)[0] + 1
lon_segs = np.split(lon_arr, breaks)
lat_segs = np.split(lat_arr, breaks)

fig, ax = plt.subplots(figsize=(11, 5.5),
                       subplot_kw={"projection": ccrs.PlateCarree()})
ax.add_feature(cfeature.LAND, facecolor="lightgray")
ax.add_feature(cfeature.OCEAN, facecolor="#dfefff")
ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
ax.add_feature(cfeature.BORDERS, linewidth=0.4, linestyle=":")
ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5, linestyle="--")

for lo, la in zip(lon_segs, lat_segs):
    ax.plot(lo, la, linewidth=1.5, color="C0", transform=ccrs.PlateCarree())

# Mark start with a filled circle
ax.plot(lon_arr[0], lat_arr[0], "o", color="C3", markersize=8,
        transform=ccrs.PlateCarree(), label="Start")
ax.set_title("ISS Ground Track, One Orbit (TEME to ITRF to WGS-84 geodetic)")
ax.set_global()
ax.legend(loc="lower left")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Orbit-local frames in one call: `rotation_with_state`
#
# The frames covered so far — GCRF, ITRF, TEME, and the intermediate CIRS/TIRS — are **time-parameterised**: their orientation depends only on the epoch, so `rotation(from, to, t)` is all you need.
#
# The satellite frames (**RTN**, **NTW**, **LVLH** — see the table at the top) also need the orbital **state**, not just the time. Rotations to and from GCRF are provided by `to_gcrf(frame, pos, vel)` / `from_gcrf(...)`, which return 3×3 direction-cosine matrices.
#
# `rotation_with_state(from, to, t, pos, vel)` is the **unified entry point** that spans both worlds. It accepts *any* pair — Earth-chain or orbit-local — and returns a quaternion. Note that the solution does **not** always go through GCRF: a pure Earth-frame pair delegates to `rotation`, which takes the shortest path through the frame graph (so e.g. `ITRF`→`TIRS` stays a single cheap polar-motion rotation), and only pairs involving an orbit frame compose through GCRF. `pos` / `vel` are the GCRF state and are only consulted when an orbit frame is involved. This lets you go straight from, say, TEME (the SGP4 output frame) to RTN in a single call instead of chaining two transforms by hand.

# %%
# Propagate the ISS to its epoch and build the GCRF state that defines
# the satellite-local RTN axes.
t = tle.epoch
pos_teme, vel_teme = sk.sgp4(tle, t)
q_t2g = sk.frametransform.qteme2gcrf(t)
pos_gcrf = q_t2g * pos_teme
vel_gcrf = q_t2g * vel_teme

# One call: TEME (the SGP4 output frame) straight to the satellite's RTN
# frame. rotation_with_state composes TEME->GCRF->RTN internally; the
# GCRF state (pos_gcrf, vel_gcrf) is what defines the RTN axes.
q_teme2rtn = sk.frametransform.rotation_with_state(
    sk.frame.TEME, sk.frame.RTN, t, pos_gcrf, vel_gcrf,
)

# Sanity check: a satellite's *own* position, expressed in its RTN frame,
# is purely radial -> [ |r|, 0, 0 ] (the R axis points along the position).
pos_rtn = q_teme2rtn * pos_teme
print(f"ISS position in RTN (m): [{pos_rtn[0]:.1f}, {pos_rtn[1]:.1f}, {pos_rtn[2]:.1f}]")
print(f"  |r| = {np.linalg.norm(pos_gcrf):.1f} m  (essentially all in the radial component)")

# The round-trip RTN -> TEME recovers the original vector:
q_rtn2teme = sk.frametransform.rotation_with_state(
    sk.frame.RTN, sk.frame.TEME, t, pos_gcrf, vel_gcrf,
)
print(f"  round-trip error: {np.linalg.norm(q_rtn2teme * pos_rtn - pos_teme):.2e} m")

# For a pure Earth-frame pair, rotation_with_state returns exactly what
# rotation() would -- the state argument is simply not consulted:
q_a = sk.frametransform.rotation_with_state(sk.frame.ITRF, sk.frame.GCRF, t, pos_gcrf, vel_gcrf)
q_b = sk.frametransform.rotation(sk.frame.ITRF, sk.frame.GCRF, t)
print(f"\nEarth-frame pair matches rotation(): "
      f"{np.linalg.norm((q_a * pos_teme) - (q_b * pos_teme)):.2e} m difference")


# %% [markdown]
# ## Summary
#
# The `satkit.frametransform` module provides all the rotations needed to convert between the standard coordinate frames used in satellite astrodynamics:
#
# - The **dispatch API** — `rotation(from_frame, to_frame, t)`, `rotation_approx(...)`, `transform_state(from, to, t, pos, vel)`, `transform_state_approx(...)` — is the preferred entry point. It selects the appropriate quaternion (or pos+vel transform with the Earth-rotation sweep term) from a `frame` pair.
# - For pairs that touch an **orbit-local** frame (`RTN`, `NTW`, `LVLH`), use `rotation_with_state(from, to, t, pos, vel)` — it handles *any* pair (Earth-chain or orbit-local) in one call and returns a quaternion. Pure Earth-frame pairs delegate to `rotation`'s shortest path (the solution does not always go through GCRF); only orbit-frame pairs compose through GCRF. `to_gcrf` / `from_gcrf` give the individual 3×3 direction-cosine matrices when you need those directly. See [Maneuver Coordinate Frames](../../guide/maneuver_frames/).
# - The per-pair functions (`qitrf2gcrf`, `qgcrf2itrf`, `qteme2gcrf`, `qteme2itrf`, and their `_approx` variants) remain available where the source / destination is hard-coded.
# - The **`_approx` variants** skip the ~2,900-term IERS CIP series and the daily EOP interpolation, running one to two orders of magnitude faster at roughly 1 arcsecond of accuracy — ideal for ground tracks and pass prediction, but not for high-precision orbit determination.
# - All time-based functions accept both scalar times and arrays, returning quaternion(s) accordingly; either a `satkit.time` or a `datetime.datetime` works for the time argument.
# - Apply rotations to 3-vectors with the `*` operator: `v_out = q * v_in`.

# %% [markdown]
# ## See Also
#
# - [`frame` reference](../../api/frame/)
# - [Frame Transforms reference](../../api/frametransform/)
# - [Maneuver Coordinate Frames](../../guide/maneuver_frames/)
# - [Time Systems tutorial](../time-systems/)
# - [Geodetic Coordinates tutorial](../geodetic-coordinates/)
