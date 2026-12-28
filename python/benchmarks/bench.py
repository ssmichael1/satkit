"""Run with an installed release build and local satkit data. See README.md."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import platform
from statistics import median
from timeit import Timer

import numpy as np
import satkit as sk


def cases(pool):
    # Independent objects give each catalog member its own SGP4 cache.
    lines = [
        "1 25544U 98067A   21275.59097222  .00016717  00000-0  10270-3 0  9003",
        "2 25544  51.6432 351.4697 0007417 130.5364 329.6482 15.48915330299357",
    ]
    catalog = [sk.TLE.from_lines(lines)[0] for _ in range(256)]
    tle = catalog[0]
    t = tle.epoch
    end = t + sk.duration(seconds=3600)
    times = sk.time.linspace(t, end, 64)
    series = sk.time.linspace(t, end, 4096)
    p, v = sk.sgp4(tle, series)
    transform = sk.frametransform.transform_state
    frames = sk.frame.TEME, sk.frame.GCRF
    yield "frame.scalar", lambda: transform(*frames, t, p[0], v[0])
    yield "frame.4096x1", lambda: transform(*frames, t, p, v)
    yield "sgp4.scalar", lambda: sk.sgp4(tle, t)
    yield "sgp4.1x4096", lambda: sk.sgp4(tle, series)
    yield "sgp4.256x1", lambda: sk.sgp4(catalog, t)
    yield "sgp4.256x64", lambda: sk.sgp4(catalog, times)
    yield "sgp4.codes.256x64", lambda: sk.sgp4(catalog, times, errflag=True)
    yield "sgp4.gcrf.256x64", lambda: sk.sgp4(catalog, times, frame=sk.frame.GCRF)

    large = sk.time.linspace(t, end, 512)
    yield "sgp4.256x512", lambda: sk.sgp4(catalog, large)
    small = catalog[:16]
    yield "sgp4.16x64", lambda: sk.sgp4(small, times)

    objects = sk.time.linspace(t, end, 100_000)
    for kind, values in [
        ("list", objects.tolist()),
        ("tuple", tuple(objects)),
        ("objects", objects),
        ("datetime64", sk.time.datetime64_array(objects)),
    ]:
        yield "gmst." + kind, lambda values=values: sk.frametransform.gmst(values)
        if kind in ("list", "tuple"):
            yield "to_datetime64." + kind, lambda values=values: sk.time.datetime64_array(values)

    state = sk.satstate(t, *sk.sgp4(tle, t, frame=sk.frame.GCRF))
    result = sk.propagate(state.to_pv(), t, duration=3600, output_phi=True)
    grid = sk.time.datetime64_array(sk.time.linspace(t, end, 32768))
    oem = sk.OEM.from_propagation(result, 60, object_name="ISS", object_id="1998-067A")
    yield "oem.interp", lambda: oem.interp(grid)
    plain = sk.propagate(state.to_pv(), t, duration=3600)
    yield "interp.no_stm", lambda: plain.interp(grid)
    yield "interp.small", lambda: result.interp(grid[:8])
    yield "interp.states", lambda: result.interp(grid)
    yield "interp.phi", lambda: result.interp(grid, output_phi=True)
    for name, job in [
        ("propagate", lambda: state.propagate(86400)),
        ("interp", lambda: result.interp(grid)),
    ]:
        def concurrent(job=job):
            a, b = pool.submit(job), pool.submit(job)
            return a.result(), b.result()

        yield name + ".serial_pair", lambda job=job: (job(), job())
        yield name + ".thread_pair", concurrent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filter", default="", help="substring of the case name")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    report = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        platform=platform.platform(),
        median_seconds={},
    )
    with ThreadPoolExecutor(2) as pool:
        for name, run in cases(pool):
            if args.filter not in name:
                continue
            timer = Timer(run)
            run()  # warm data and initialization caches
            loops = 1
            while timer.timeit(loops) < 0.025:
                loops *= 2
            seconds = median(timer.repeat(args.repeat, loops)) / loops
            report["median_seconds"][name] = seconds
            if not args.json:
                print(f"{name:26} {seconds * 1e6:12.2f} us")
    if not report["median_seconds"]:
        parser.error("no matching benchmarks")
    if args.json:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
