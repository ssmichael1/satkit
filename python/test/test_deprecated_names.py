"""Deprecated names: the ``as_X`` aliases removed in 0.25, and the names that
still warn.

The ``as_X`` conversions on ``time`` and ``quaternion`` were renamed ``to_X``
in 0.23 (paired with the ``from_X`` constructors), warned through 0.24 and
were removed in 0.25, with ``frametransform.eop_source()``.
"""

import os

import pytest

import satkit as sk


T = sk.time(2023, 6, 3, 6, 19, 34.25)
Q = sk.quaternion.rotz(0.3) * sk.quaternion.roty(-0.2) * sk.quaternion.rotx(0.1)

# (object, removed name, its replacement)
REMOVED = [
    (T, "as_date", "to_date"),
    (T, "as_gregorian", "to_gregorian"),
    (T, "as_datetime", "to_datetime"),
    (T, "as_mjd", "to_mjd"),
    (T, "as_jd", "to_jd"),
    (T, "as_unixtime", "to_unixtime"),
    (T, "as_iso8601", "to_iso8601"),
    (T, "as_rfc3339", "to_rfc3339"),
    (Q, "as_rotation_matrix", "to_rotation_matrix"),
    (Q, "as_euler", "to_euler"),
]


@pytest.mark.parametrize("obj, old, new", REMOVED, ids=[r[1] for r in REMOVED])
def test_alias_is_removed(obj, old, new):
    assert not hasattr(obj, old)
    with pytest.raises(AttributeError, match=old):
        getattr(obj, old)
    getattr(obj, new)()


def test_eop_source_is_removed():
    assert not hasattr(sk.frametransform, "eop_source")
    assert sk.frametransform.eop_coverage() is not None


def test_warning_points_at_caller():
    """The warning is attributed to this file, not the binding."""
    with pytest.warns(DeprecationWarning, match=r"use satkit\.time\.to_datetime\(\)") as record:
        got = T.datetime()
    assert got == T.to_datetime()
    assert len(record) == 1
    assert record[0].filename == __file__


def _kepler():
    return sk.kepler(7000e3, 0.01, 0.9, 0.3, 0.2, 0.1)


def test_kepler_w_warning_points_at_caller():
    """kepler.w (getter and setter) warns from the caller's line."""
    k = _kepler()
    with pytest.warns(DeprecationWarning, match="kepler.argp") as record:
        w = k.w
    assert w == k.argp
    assert len(record) == 1
    assert record[0].filename == __file__
    with pytest.warns(DeprecationWarning) as record:
        k.w = 0.5
    assert k.argp == 0.5
    assert record[0].filename == __file__


def test_kepler_w_warning_shown_by_default_in_main():
    """Attributed to ``__main__``, the default filters show it (they hide a
    DeprecationWarning attributed to ``<sys>``)."""
    import subprocess
    import sys

    code = "import satkit as sk; k = sk.kepler(7000e3, 0.01, 0.9, 0.3, 0.2, 0.1); k.w"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONWARNINGS"}
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True
    )
    assert "DeprecationWarning: kepler.w is deprecated" in out.stderr
    assert "<string>:1" in out.stderr
