"""``time.to_datetime64()`` and ``time.datetime64_array()``: the inverse of
reading a ``numpy.datetime64`` as a time (a UTC label, whole microseconds)."""

import datetime

import numpy as np
import pytest

import satkit as sk

UTC = datetime.timezone.utc

# Largest |UTC microseconds| a datetime64 is read from: the int64 range less a day
MAX_US = 2**63 - 1 - 86_400_000_000


def test_scalar_type_unit_and_value():
    t = sk.time(2024, 1, 1, 12, 0, 0.5)
    d = t.to_datetime64()
    assert type(d) is np.datetime64
    assert d.dtype == np.dtype("datetime64[us]")
    assert d == np.datetime64("2024-01-01T12:00:00.500000")
    assert sk.time(d) == t


@pytest.mark.parametrize(
    "label",
    [
        "1970-01-01T00:00:00.000000",
        "1969-12-31T23:59:59.999999",
        "2024-02-29T23:59:59.999999",
        "2017-01-01T00:00:00.000000",  # just after a leap second
        "2016-12-31T23:59:59.999999",  # just before it
        "1972-01-01T00:00:00.000000",
        "1971-12-31T23:59:59.999999",  # pre-1972 UTC model
        "1965-06-15T12:34:56.789012",
        "1961-01-01T00:00:00.000001",
        "1960-12-31T23:59:59.999999",  # before UTC is defined
        "1900-01-01T00:00:00.000000",
        "0001-01-01T00:00:00.000000",
        "9999-12-31T23:59:59.999999",
        "-4712-01-01T12:00:00.000000",
        "25000-06-01T00:00:00.000001",
    ],
)
def test_round_trip_from_label(label):
    d = np.datetime64(label, "us")
    assert sk.time(d).to_datetime64() == d


def test_round_trip_from_time():
    for t in (
        sk.time(2024, 1, 1),
        sk.time(1965, 6, 15, 12, 34, 56.789012),
        sk.time(1900, 1, 1),
        sk.time(2016, 12, 31, 23, 59, 59.999999),
        sk.time.from_mjd(51544.5, sk.timescale.TT),
    ):
        assert sk.time(t.to_datetime64()) == t


def test_random_round_trips():
    rng = np.random.default_rng(309)
    # Around the pre-1972 UTC model and the leap-second era (1955 to 2035)
    near = rng.integers(-473_385_600_000_000, 2_051_222_400_000_000, 2000)
    # The whole accepted range
    wide = rng.integers(-MAX_US, MAX_US, 2000, endpoint=True)
    counts = np.concatenate([near, wide]).astype("datetime64[us]")
    out = sk.time.datetime64_array(counts)
    assert out.dtype == np.dtype("datetime64[us]")
    assert np.array_equal(out, counts)
    for d in counts[::400]:
        assert sk.time(d).to_datetime64() == d


def test_matches_to_datetime_and_unixtime():
    t = sk.time(2023, 3, 5, 11, 3, 45.453)
    d = t.to_datetime64()
    # A UTC label: the same fields as the aware-UTC datetime
    assert d.astype(datetime.datetime).replace(tzinfo=UTC) == t.to_datetime()
    assert d.astype("int64") / 1.0e6 == t.to_unixtime()


def test_microsecond_rounding():
    # A finer unit rounds to the nearest microsecond on the way in (halves
    # to the later one); the result is that microsecond exactly
    for ns, us in (("000001499", "000001"), ("000001500", "000002"), ("000002499", "000002")):
        d = np.datetime64(f"2024-01-01T12:00:00.{ns}", "ns")
        assert sk.time(d).to_datetime64() == np.datetime64(f"2024-01-01T12:00:00.{us}", "us")
    # Before 1970 a half still goes to the later microsecond
    d = np.datetime64("1969-12-31T23:59:59.999998500", "ns")
    assert sk.time(d).to_datetime64() == np.datetime64("1969-12-31T23:59:59.999999", "us")
    # Coarser units are exact
    assert sk.time(np.datetime64("2024-03", "M")).to_datetime64() == np.datetime64(
        "2024-03-01T00:00:00", "us"
    )


def test_leap_second():
    # datetime64 has no 23:59:60: the leap second repeats 23:59:59, as in
    # to_datetime() and to_unixtime(), so it does not round-trip
    t = sk.time(2016, 12, 31, 23, 59, 60.5)
    d = t.to_datetime64()
    assert d == np.datetime64("2016-12-31T23:59:59.500000")
    assert d.astype(datetime.datetime).replace(tzinfo=UTC) == t.to_datetime()
    assert d.astype("int64") / 1.0e6 == t.to_unixtime()
    assert sk.time(d) == sk.time(2016, 12, 31, 23, 59, 59.5)
    assert t - sk.time(d) == sk.duration(seconds=1)
    # The same in the array form
    arr = sk.time.datetime64_array([t, sk.time(2017, 1, 1)])
    assert arr[0] == d and arr[1] == np.datetime64("2017-01-01")


def test_range_bounds():
    us = sk.duration(microseconds=1)
    for count in (MAX_US, -MAX_US):
        d = np.datetime64(count, "us")
        t = sk.time(d)
        assert t.to_datetime64() == d
        assert sk.time.datetime64_array([t])[0] == d
        with pytest.raises(OverflowError, match="index 1"):
            sk.time.datetime64_array(np.array([0, count + (1 if count > 0 else -1)], dtype="datetime64[us]"))
        # One microsecond further is not read back, so it is not written
        beyond = t + us if count > 0 else t - us
        with pytest.raises(OverflowError, match="numpy.datetime64"):
            beyond.to_datetime64()
        with pytest.raises(OverflowError, match="index 1"):
            sk.time.datetime64_array([t, beyond])


def test_array_inputs():
    t0 = sk.time(2024, 1, 1)
    times = [t0 + sk.duration.from_seconds(0.25 * i) for i in range(5)]
    expected = np.datetime64("2024-01-01", "us") + np.arange(5) * np.timedelta64(250, "ms")
    for arg in (times, tuple(times), np.array(times, dtype=object)):
        out = sk.time.datetime64_array(arg)
        assert out.dtype == np.dtype("datetime64[us]") and out.shape == (5,)
        assert np.array_equal(out, expected)
    # Element by element agrees with the scalar method
    assert np.array_equal(np.array([t.to_datetime64() for t in times]), expected)
    # Mixed element types, and a datetime64 array of another unit
    mixed = [t0, datetime.datetime(2024, 1, 1, tzinfo=UTC), np.datetime64("2024-01-01", "D")]
    assert np.array_equal(sk.time.datetime64_array(mixed), np.repeat(expected[:1], 3))
    days = np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[D]")
    out = sk.time.datetime64_array(days)
    assert out.dtype == np.dtype("datetime64[us]") and np.array_equal(out, days)
    # Empty
    empty = sk.time.datetime64_array([])
    assert empty.dtype == np.dtype("datetime64[us]") and empty.shape == (0,)
    # The result is a time input again
    assert sk.time.datetime64_array(sk.time.datetime64_array(times)).tolist() == expected.tolist()


def test_array_rejects_non_arrays():
    for bad in (sk.time(2024, 1, 1), np.datetime64("2024-01-01"), 1.0, "2024-01-01", [1.0]):
        with pytest.raises(TypeError):
            sk.time.datetime64_array(bad)
    for unit in ("s", "us"):
        with pytest.raises(ValueError, match="index 1.*NaT"):
            sk.time.datetime64_array(np.array(["2024-01-01", "NaT"], dtype=f"datetime64[{unit}]"))
