# Python binding benchmarks

Use a release build installed with `python -m pip install -e ".[test]"` and
the same local satkit data for both revisions. From the repository root, run
the same script with each environment's interpreter.

```sh
python python/benchmarks/bench.py
python python/benchmarks/bench.py --filter sgp4 --repeat 9 --json > sgp4.json
```

Each case warms the caches, doubles the loop count until a sample takes
at least 25 ms, then reports the median time per call over five samples
by default. Text uses microseconds and JSON uses seconds. Run on an idle
machine. Timings are for local comparisons and have no CI pass threshold.

Sizes are satellites × epochs. The catalog uses independent copies of one
ISS element set for reproducible near-Earth propagation. Frame cases convert
TEME to GCRF. Interpolation samples 32,768 epochs from a propagation with a
state transition matrix. Paired cases time two calls, either back to back
or submitted to a persistent two-thread pool. They include scheduling,
Python argument conversion and NumPy result creation. Compare each thread
pair to its serial pair on the same machine.
