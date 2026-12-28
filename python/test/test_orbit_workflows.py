"""Time grids, frame conversions and propagation across the Python API."""

from datetime import timedelta

import numpy as np
import pytest

import satkit as sk
from shared import ISS_2021, STARLINK_3118


@pytest.fixture
def tle():
    return sk.TLE.from_lines(ISS_2021)[0]


def test_elapsed_time_grids():
    start = sk.time(2016, 12, 31, 23, 59, 59)
    leap = sk.time(2016, 12, 31, 23, 59, 60)
    stop = sk.time(2017, 1, 1)
    times = sk.time.linspace(start, stop, 3)
    assert times.dtype == object
    assert times.tolist() == [start, leap, stop]
    assert sk.time.linspace(stop, start, 2, endpoint=False).tolist() == [stop, leap]
    assert sk.time.linspace(start, stop, 1).tolist() == [start]
    assert sk.time.linspace(start, stop, 0).shape == (0,)
    assert sk.time.linspace(start, stop).shape == (50,)
    assert sk.time.arange(start, stop, sk.duration(seconds=1)).tolist() == [start, leap]
    assert sk.time.arange(stop, start, timedelta(seconds=-1)).tolist() == [stop, leap]
    assert sk.time.arange(start, stop, -1).shape == (0,)
    assert sk.time.arange(start, start, 1).shape == (0,)


def test_microsecond_grid():
    start = sk.time(2024, 1, 1)
    stop = start + sk.duration(microseconds=10)
    times = sk.time.linspace(start.to_datetime(), stop.to_datetime64(), 4)
    assert [(t - start).microseconds for t in times] == [0, 3, 7, 10]
    assert [(t - start).microseconds for t in sk.time.arange(start, stop, 3e-6)] == [0, 3, 6, 9]
    with pytest.raises(ValueError):
        sk.time.linspace(start, stop, -1)
    for step in (0, 1e-9, float("nan")):
        with pytest.raises(ValueError):
            sk.time.arange(start, stop, step)
    with pytest.raises(TypeError):
        sk.time.arange(start, stop, "1")


@pytest.mark.parametrize("frame", [sk.frame.ITRF, sk.frame.GCRF])
def test_sgp4_and_batch_transform(tle, frame):
    other = sk.TLE.from_lines(STARLINK_3118)[0]
    times = sk.time.arange(tle.epoch, tle.epoch + sk.duration(minutes=3), 60)
    sources = [tle, other.to_omm()]
    p, v = sk.sgp4(sources, times)
    transform = sk.frametransform.transform_state
    expected = np.array([
        [transform(sk.frame.TEME, frame, t, pi, vi) for t, pi, vi in zip(times, ps, vs)]
        for ps, vs in zip(p, v)
    ])
    assert expected.shape == (2, 3, 2, 3)
    for pos, vel in (transform(sk.frame.TEME, frame, times, p, v),
                     sk.sgp4(sources, times, frame=frame)):
        np.testing.assert_allclose(pos, expected[:, :, 0], rtol=1e-13)
        np.testing.assert_allclose(vel, expected[:, :, 1], rtol=1e-13)
    # Noncontiguous views, scalar epoch with several satellites, single OMM.
    np.testing.assert_allclose(
        transform(sk.frame.TEME, frame, times[::-1].tolist(), p[0, ::-1], v[0, ::-1]),
        sk.sgp4(tle, times[::-1].tolist(), frame=frame),
    )
    np.testing.assert_allclose(
        transform(sk.frame.TEME, frame, times[0], p[:, 0], v[:, 0]),
        sk.sgp4(sources, times[0], frame=frame),
    )
    np.testing.assert_allclose(sk.sgp4(sources[1], times[0], frame=frame), expected[1, 0])


def test_frame_shapes_and_errors(tle):
    t = tle.epoch
    transform = sk.frametransform.transform_state
    for sources, times, shape in (
        (tle, [], (0, 3)), ([tle], [t], (1, 1, 3)), ([], [t], (0, 1, 3)),
        ([], t, (0, 3)), ([tle], [], (1, 0, 3)), (tle, [t], (1, 3)),
    ):
        pv = sk.sgp4(sources, times, frame=sk.frame.GCRF)
        assert all(a.shape == shape for a in pv)
        out = transform(sk.frame.GCRF, sk.frame.ITRF, times, *pv)
        assert all(a.shape == shape for a in out)
    p, v = sk.sgp4(tle, [t, t])
    with pytest.raises(ValueError):
        transform(sk.frame.TEME, sk.frame.ITRF, [t], p, v)
    with pytest.raises(ValueError):
        transform(sk.frame.TEME, sk.frame.ITRF, [t, t], p, v[0])
    with pytest.raises(ValueError):
        sk.sgp4(tle, t, frame=sk.frame.RTN)
    xp = sk.TLE.from_lines(ISS_2021)[0]
    xp.ephem_type = 4
    p, v, err = sk.sgp4([tle, xp], t, frame=sk.frame.ITRF, errflag=True)
    assert np.isnan(p[1]).all() and np.isnan(v[1]).all()
    assert err.tolist() == [0, int(sk.sgp4_error.unsupported)]
    with pytest.raises(RuntimeError):
        sk.satstate.from_tle(xp, t)


def test_state_conversions_and_tuple_propagation(tle):
    t = tle.epoch + sk.duration(minutes=5)
    state = sk.satstate.from_tle(tle, t)
    assert state.time == t and state.cov is None
    pv = state.to_pv()
    np.testing.assert_allclose(pv, sk.sgp4(tle, t, frame=sk.frame.GCRF))
    np.testing.assert_array_equal(sk.satstate.from_pv(t, *pv).to_pv(), pv)
    np.testing.assert_allclose(state.to_kepler().to_pv(), pv, rtol=1e-11)
    expected = sk.propagate(np.concatenate(pv), t, duration=60)
    actual = sk.propagate(pv, t, duration=60)
    np.testing.assert_array_equal(actual.pos, expected.pos)
    np.testing.assert_array_equal(actual.vel, expected.vel)
    with pytest.raises(ValueError):
        sk.propagate((pv[0][:2], pv[1]), t, duration=60)
    with pytest.raises(TypeError):
        sk.propagate(pv, t, duration=60, pos=pv[0], vel=pv[1])
