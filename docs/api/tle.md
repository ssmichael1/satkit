# Two-Line Element Sets, OMMs, and SGP4

API reference for the SGP4 analytic propagator and its inputs. For background, see:

- [TLEs, SGP4 & OMMs](../guide/tle.md) — theory and format descriptions
- Primary sources: [Hoots & Roehrich (1980)](../guide/references.md#hoots1980) and [Vallado et al. (2006)](../guide/references.md#vallado2006) for SGP4; [Vallado & Crawford (2008)](../guide/references.md#vallado2008) for TLE fitting; [CCSDS 502.0-B-3](../guide/references.md#ccsds502) for OMMs
- Tutorials: [Two-Line Element Set](../tutorials/two-line-element-set.py), [Orbital Mean-Element Message](../tutorials/orbital-mean-element-message.py), [TLE Fitting](../tutorials/tle-fitting.py), [SGP4 vs Numerical Propagation](../tutorials/sgp4-vs-numerical-propagation.py)

## Choosing an output frame

`sgp4` returns TEME position and velocity by default. Use `frame=sk.frame.ITRF` for ground tracks or `frame=sk.frame.GCRF` for comparison with the numerical propagator. The conversion uses [transform_state](frametransform.md), including the rotating-frame velocity correction and the same Earth orientation data requirements. The frame choice leaves array shapes and SGP4 error codes unchanged.

::: satkit.TLE

::: satkit.TLEWarning

::: satkit.tlefitstatus

::: satkit.sgp4

::: satkit.sgp4_error

::: satkit.sgp4_gravconst

::: satkit.sgp4_opsmode

::: satkit.omm_from_url

::: satkit.omm_from_file

::: satkit.omm_from_text

::: satkit.OMMDict

::: satkit.TLEFitResult
