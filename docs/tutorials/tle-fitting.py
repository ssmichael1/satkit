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
# # TLE Fitting
#
# Two-Line Element sets (TLEs) are the standard format for distributing satellite orbital elements, but they degrade in accuracy over time. When higher-fidelity state vectors are available (e.g., from GPS or precision orbit determination), it is useful to fit a new TLE to those states.
#
# `satkit.TLE.fit_from_states` performs this fit using Levenberg-Marquardt non-linear least-squares optimization ([Marquardt 1963](../../guide/references/#marquardt1963)), the approach described for SGP4 by [Vallado & Crawford (2008)](../../guide/references/#vallado2008). It tunes the TLE orbital parameters to minimize the difference between the input state positions and the SGP4-predicted positions. Input states are assumed to be in the GCRF frame and are internally rotated to the TEME frame used by SGP4.

# %% [markdown]
# ## Generate Test Data
#
# To demonstrate the fitting, we create a synthetic truth trajectory by propagating a circular orbit at 450 km altitude with satkit's high-precision propagator. We then sample position and velocity states every 10 minutes over one day, and fit a TLE to those samples.

# %%
# Imports
import satkit as sk
import numpy as np
import math as m

# Create a high-precision state
# Altitude for circular orbit
altitude = 450e3

# Radius & velocity
r0 = altitude + sk.consts.earth_radius
v0 = m.sqrt(sk.consts.mu_earth / r0)

# Inclination
inclination = 15 * m.pi / 180.0

# Create the state (3D position in meters, 3D velocity in meters / second)
state0 = np.array([r0, 0, 0, 0, v0 * m.cos(inclination), v0 * m.sin(inclination)])
# Make up an epoch
time0 = sk.time(2024, 3, 15, 13, 0, 0)

# Propagate the state forward by a day with high-precision propagator
res = sk.propagate(state0, time0, time0 + sk.duration(days=1.0))

# Get interpolated states every 10 minutes
times = [time0 + sk.duration(minutes=i) for i in range(0, 1440, 10)]
states = [res.interp(t) for t in times]

# Fit the TLE
(tle, fitresults) = sk.TLE.fit_from_states(states, times, time0 + sk.duration(days=0.5))  # type: ignore

# Print the result
print(tle)
print(fitresults["converged"])

# %% [markdown]
# ## The Fit Summary
#
# `fit_from_states` returns the fitted TLE and a dictionary describing the fit: the termination `status`, whether it `converged`, the residual norm before and after (`orig_norm`, `best_norm`), and the iteration and residual-evaluation counts.
#
# Two things to keep in mind when reading the result:
#
# - The fitted elements are SGP4 **mean** elements. They reproduce the input states only through `sk.sgp4`, with the same gravity constants and ops mode used in the fit (the defaults of both functions match), and are not the osculating elements of the orbit.
# - The drag term $B^*$ is a free parameter of the fit, so it absorbs whatever along-track difference remains between SGP4 and the input. The truth trajectory here was propagated without drag (no `satproperties`), so the fitted $B^*$ is not a physical drag coefficient and can come out negative.

# %%
print(fitresults)
print()
print("\n".join(tle.to_2line()))
print(f"B* = {tle.bstar:.3e}")

# %% [markdown]
# ## Evaluate Fit Quality
#
# Compare the fitted TLE against the original states by propagating the TLE with SGP4, rotating from TEME to GCRF, and computing position differences. Since TLEs are a simplified analytical model, some residual error is expected even with a perfect fit.

# %%
# Compute position errors (differences between TLE & state)

# Get the positions from sgp4
(pteme, vteme) = sk.sgp4(tle, times)
# Rotate positions from TEME to GCRF frame
pgcrf = [q * p for q, p in zip(sk.frametransform.rotation(sk.frame.TEME, sk.frame.GCRF, times), pteme)]
# Take difference between state vector and SGP4 positions, and compute norm
pdiff = [p - s[0:3] for p, s in zip(pgcrf, states)]
pdiff = np.array([np.linalg.norm(p) for p in pdiff])


# Plot position errors
from pathlib import Path
import matplotlib.pyplot as plt

if Path("../satkit.mplstyle").is_file():
    import scienceplots  # register the documentation styles
    plt.style.use(["science", "no-latex", "../satkit.mplstyle"])
# %config InlineBackend.figure_formats = ['svg']

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot([t.to_datetime() for t in times], pdiff, color="black", linewidth=2)
ax.set_xlabel("Time")
ax.set_ylabel("Position Error (m)")
ax.set_title("TLE Fitting Position Errors")
fig.autofmt_xdate()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## See Also
#
# - [TLEs, SGP4 & OMMs](../../guide/tle/)
# - [TLE & SGP4 reference](../../api/tle/)
# - [SGP4 vs Numerical Propagation tutorial](../sgp4-vs-numerical-propagation/)
# - [Optical Observations tutorial](../optical-observations-of-satellites/)
