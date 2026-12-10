"""Acceptance timing for the explicit-support matching entry.

Pinned case from the task contract: seed 18, 24 sources x 20 targets,
two-dimensional squared Euclidean distance, entropy regularization 0.3,
fully allowed reference support.  The median of three solving rounds must be
at most 90.45 ms (in-process, same convention as the contract).
"""
import statistics
import time

from masslab import distances, fixture, match


def timed_match(row, explicit_all_edges=False):
    cost = distances(row)
    edges = [[i, j] for i in range(len(row["x"])) for j in range(len(row["y"]))] \
        if explicit_all_edges else None
    start = time.perf_counter_ns()
    result = match(cost, row["a"], row["b"], row["epsilon"], edges=edges)
    elapsed_ns = time.perf_counter_ns() - start
    assert result["status"] == "converged", result["status"]
    assert result["residual"] <= 1e-9, result["residual"]
    return elapsed_ns


def main():
    row = fixture(24, 20, seed=18)
    # Warm up the native library/loader once; the measured contract is the
    # three solving rounds below (first process call cost is not a solve).
    timed_match(row)

    plain = [timed_match(row) for _ in range(3)]
    explicit = [timed_match(row, explicit_all_edges=True) for _ in range(3)]
    plain_median_ms = statistics.median(plain) / 1e6
    explicit_median_ms = statistics.median(explicit) / 1e6
    limit_ms = 90.45
    print("plain rounds ms:", [round(t / 1e6, 4) for t in plain],
          "median=%.4f ms" % plain_median_ms)
    print("explicit-all-edges rounds ms:", [round(t / 1e6, 4) for t in explicit],
          "median=%.4f ms" % explicit_median_ms)
    assert plain_median_ms <= limit_ms, plain_median_ms
    assert explicit_median_ms <= limit_ms, explicit_median_ms
    print("PASS: median within %.2f ms limit" % limit_ms)


if __name__ == "__main__":
    main()
