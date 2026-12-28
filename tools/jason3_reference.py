"""Prepare CNES POE-G Jason-3 reference and frozen one-day fits for the AVX2 trial."""
import gzip
import hashlib
from pathlib import Path
import subprocess

import numpy as np
import satkit as sk

START = sk.time(2025, 5, 20, scale=sk.timescale.GPS)
DAY = 86400
PRODUCTS = {
    "ssaja330.b25131.e25141.DG_.sp3.001.Z": "9cb0c2e516adbd9512e5f0bc41077088be154ff500106baf17b3848fca7c2301",
    "ssaja330.b25141.e25151.DG_.sp3.001.Z": "ce5e0950a029d970de94933065f353b80c5ea99a5cfca81a85e06854daa8d275",
}


def products():
    for name, digest in PRODUCTS.items():
        path = Path(name)
        if not path.exists():
            subprocess.run(["curl", "--fail", "--silent", "--show-error", "--retry", "2",
                            "--max-time", "90", "--output", name,
                            f"ftp://doris.ign.fr/pub/doris/products/orbits/ssa/ja3/{name}"],
                           check=True)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected product checksum for {path}")
        yield path


def read_sp3(path):
    raw = path.read_bytes()
    if raw.startswith(b"\x1f\x8b"):
        raw = gzip.decompress(raw)
    elif raw.startswith(b"\x1f\x9d"):
        raw = subprocess.run(["gzip", "-dc"], input=raw, capture_output=True, check=True).stdout
    scale = sat = t = None
    for line in raw.decode("ascii").splitlines():
        if line.startswith("%c") and scale is None:
            tag = line[9:12].strip()
            if tag not in ("UTC", "TAI", "GPS"):
                raise ValueError(f"{path}: unsupported SP3 time system {tag!r}")
            scale = getattr(sk.timescale, tag)
        elif line.startswith("*"):
            if scale is None:
                raise ValueError(f"{path}: missing time system")
            fields = line[1:].split()
            t = sk.time(*map(int, fields[:5]), float(fields[5]), scale=scale)
        elif line.startswith("P") and t is not None:
            sat = sat or line[1:4]
            if line[1:4] != sat:
                raise ValueError(f"{path}: expected one satellite")
            p = np.array([float(line[i:i+14]) for i in (4, 18, 32)]) * 1000
            if not 7.6e6 < np.linalg.norm(p) < 7.8e6:
                raise ValueError(f"{path}: invalid Jason-3 radius at {t}")
            if line[78:80].strip():
                raise ValueError(f"{path}: maneuver or predicted position at {t}")
            yield t, p


def load(paths, days):
    points = {}
    for path in sorted(paths):
        for t, p in read_sp3(path):
            sec = (t - START).seconds
            if 0 <= sec <= days * DAY:
                if sec in points and np.linalg.norm(points[sec] - p) > 1:
                    raise ValueError(f"Conflicting overlapping arcs at {t}")
                points[sec] = p
    seconds = np.array(sorted(points))
    if len(seconds) < 9 or seconds[0] > 60 or seconds[-1] < days * DAY - 60:
        raise ValueError("Insufficient SP3 coverage for requested arc")
    if np.diff(seconds).max() > 120:
        raise ValueError("SP3 gap over 120 seconds")
    times = [START + sk.duration.from_seconds(s) for s in seconds]
    return seconds, np.array([sk.frametransform.qitrf2gcrf(t) * points[s]
                              for t, s in zip(times, seconds)])


def propagate(x, degree, times):
    settings = sk.propsettings(gravity_degree=degree, gravity_order=degree,
                               abs_error=1e-14, rel_error=1e-14,
                               use_spaceweather=False, require_eop_coverage=True)
    result = sk.propagate(x[:6], times[0], times[-1], propsettings=settings,
                          satproperties=sk.satproperties(cdaoverm=0., craoverm=x[6]))
    return np.asarray(result.interp(times))[:, :3]


def fit(degree, times, p):
    # Derive the initial velocity from fit data only, allowing uneven samples.
    dt = [(t - times[0]).seconds for t in times[:9]]
    v = np.polynomial.polynomial.polyfit(dt, p[:9] - p[0], 8)[1]
    x = np.r_[p[0], v, .02]
    steps = np.array([.5]*3 + [5e-4]*3 + [.001])

    def residual(x):
        return (propagate(x, degree, times) - p).ravel()

    r = residual(x)
    for _ in range(10):
        jac = np.column_stack([residual(x + h) - r for h in np.diag(steps)])
        delta, _, rank, _ = np.linalg.lstsq(jac, -r, rcond=None)
        if rank != 7:
            raise ValueError("Rank deficient fit")
        if x[6] + delta[6] * steps[6] < 0:
            # Solve the constrained linear step with the SRP coefficient at zero.
            delta[6] = -x[6] / steps[6]
            delta[:6] = np.linalg.lstsq(jac[:, :6], -r - jac[:, 6]*delta[6], rcond=None)[0]
        trial = x + delta * steps
        trial[6] = max(0., trial[6])
        new = residual(trial)
        if np.linalg.norm(new) >= np.linalg.norm(r):
            break
        x, r = trial, new
        if np.max(abs(delta)) < 1e-3:
            break
    else:
        raise ValueError(f"Fit failed to converge for degree {degree}")
    return x



def main():
    seconds, p = load(products(), 8)
    np.testing.assert_array_equal(seconds, 41 + 60 * np.arange(11520))
    if not np.isfinite(p).all():
        raise ValueError("Invalid reference position")
    times = [START + sk.duration.from_seconds(float(t)) for t in seconds[:1440]]
    p[1440:].astype("<f8").tofile("jason3-gcrf.bin")
    with open("jason3-fits.txt", "w") as output:
        for degree in (16, 40, 70):
            state = fit(degree, times, p[:1440])
            print(degree, *map(float, state), file=output)


if __name__ == "__main__":
    main()
