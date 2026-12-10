"""Acceptance tests for explicit forbidden edges and support-aware matching.

These tests encode the task contract:
  * forbidden-edge mass is exactly 0.0 (finite large costs are not a substitute);
  * disconnected supports and Hall-infeasible supports are handled;
  * infeasible results carry a recomputable source-group / reachable-targets
    witness with both mass sums;
  * iteration non-convergence is a distinct status from proven infeasibility;
  * balanced components, zero-edge supports, duplicate edges and near-saturated
    subsets are all checkable;
  * seed-18 24x20 squared-distance eps=0.3 all-allowed solving stays within the
    90.45 ms three-round median limit and small feasible samples match an
    independent reference to 1e-7.
"""
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from masslab import (  # noqa: E402
    InfeasibleMatchError,
    Reader,
    _native_masked,
    connected_components,
    distances,
    fixture,
    hall_witness,
    match,
    match_record,
    normalize_support,
    solve,
    solve_edges,
    solve_forbidden,
    solve_masked,
    solve_with_forbidden,
)


# ---------------------------------------------------------------------------
# Independent reference: plain masked Sinkhorn (same mathematical fixed point,
# written separately from the production Newton path and the native kernel).
# ---------------------------------------------------------------------------

def reference_sinkhorn(cost, a, b, allowed, epsilon=0.3, limit=200000, tol=1e-13):
    n, m = len(a), len(b)
    f = [0.0] * n
    g = [0.0] * m

    def row_lse(i, gg):
        peak = -math.inf
        for j in range(m):
            if allowed[i][j]:
                peak = max(peak, (gg[j] - cost[i][j]) / epsilon)
        total = 0.0
        for j in range(m):
            if allowed[i][j]:
                total += math.exp((gg[j] - cost[i][j]) / epsilon - peak)
        return peak + math.log(total)

    def col_lse(j, ff):
        peak = -math.inf
        for i in range(n):
            if allowed[i][j]:
                peak = max(peak, (ff[i] - cost[i][j]) / epsilon)
        total = 0.0
        for i in range(n):
            if allowed[i][j]:
                total += math.exp((ff[i] - cost[i][j]) / epsilon - peak)
        return peak + math.log(total)

    plan = [[0.0] * m for _ in range(n)]
    residual = math.inf
    iterations = limit
    for it in range(1, limit + 1):
        nf = [epsilon * (math.log(a[i]) - row_lse(i, g)) for i in range(n)]
        ng = [epsilon * (math.log(b[j]) - col_lse(j, nf)) for j in range(m)]
        shift = nf[0]
        f = [x - shift for x in nf]
        g = [x + shift for x in ng]
        rows = [0.0] * n
        cols = [0.0] * m
        for i in range(n):
            for j in range(m):
                if allowed[i][j]:
                    p = math.exp((f[i] + g[j] - cost[i][j]) / epsilon)
                    plan[i][j] = p
                    rows[i] += p
                    cols[j] += p
                else:
                    plan[i][j] = 0.0
        residual = max([abs(rows[i] - a[i]) for i in range(n)]
                       + [abs(cols[j] - b[j]) for j in range(m)])
        iterations = it
        if residual <= tol:
            break
    return plan, residual, iterations


def fsum(indices, values):
    return math.fsum(values[k] for k in indices)


def assert_marginals(testcase, result, a, b, tol=1e-8):
    plan = result["plan"]
    row_err = max(abs(math.fsum(row) - a[i]) for i, row in enumerate(plan))
    col_err = max(abs(math.fsum(plan[i][j] for i in range(len(a))) - b[j])
                  for j in range(len(b)))
    testcase.assertLessEqual(max(row_err, col_err), tol,
                             msg="marginal error %r" % (max(row_err, col_err),))
    return row_err, col_err


class SupportNormalizationTests(unittest.TestCase):
    def test_default_is_dense(self):
        s = normalize_support(3, 2)
        self.assertEqual(s["mode"], "dense")
        self.assertEqual(s["allowed_count"], 6)
        self.assertEqual(s["forbidden_count"], 0)
        self.assertTrue(all(all(row) for row in s["rows"]))

    def test_edges_dedup_and_duplicate_report(self):
        s = normalize_support(2, 2, edges=[(0, 0), (0, 0), (1, 1), (0, 0)])
        self.assertEqual(s["edges"], [(0, 0), (1, 1)])
        self.assertEqual(s["raw_edge_count"], 4)
        self.assertEqual(s["duplicate_count"], 2)
        dup = {tuple(d["edge"]): d["count"] for d in s["duplicates"]}
        self.assertEqual(dup[(0, 0)], 3)
        self.assertEqual(s["adj"][0], [0])
        self.assertEqual(s["radj"][1], [1])

    def test_forbidden_is_complement(self):
        s = normalize_support(3, 3, forbidden=[(0, 0), (2, 2)])
        self.assertEqual(s["allowed_count"], 7)
        self.assertEqual(s["forbidden_count"], 2)
        self.assertEqual(s["rows"][0][0], 0)
        self.assertEqual(s["rows"][2][2], 0)
        self.assertEqual(s["rows"][1][1], 1)

    def test_mask_matrix(self):
        mask = [[True, False], [False, True]]
        s = normalize_support(2, 2, allowed=mask)
        self.assertEqual(s["edges"], [(0, 0), (1, 1)])
        self.assertEqual(s["mode"], "mask")

    def test_specs_mutually_exclusive_and_range_checked(self):
        with self.assertRaises(ValueError):
            normalize_support(2, 2, edges=[(0, 0)], forbidden=[(1, 1)])
        with self.assertRaises(ValueError):
            normalize_support(2, 2, edges=[(0, 2)])
        with self.assertRaises(ValueError):
            normalize_support(2, 2, edges=[(0, "x")])
        with self.assertRaises(ValueError):
            normalize_support(2, 2, edges=[(0,)])

    def test_component_structure_includes_isolated_nodes(self):
        s = normalize_support(3, 2, edges=[(0, 0)])
        comps = connected_components(3, 2, s["adj"], s["radj"])
        flat = [(tuple(c["sources"]), tuple(c["targets"])) for c in comps]
        self.assertIn(((0,), (0,)), flat)
        self.assertIn(((1,), ()), flat)
        self.assertIn(((2,), ()), flat)
        self.assertIn(((), (1,)), flat)


class WitnessTests(unittest.TestCase):
    def test_every_node_has_edges_but_infeasible(self):
        # Path support: source 0 can only reach target 0; demand .9 > supply .5.
        # Every one of the four vertices has degree >= 1.
        a, b = [0.9, 0.1], [0.5, 0.5]
        edges = [(0, 0), (1, 0), (1, 1)]
        s = normalize_support(2, 2, edges=edges)
        for i in range(2):
            self.assertTrue(s["adj"][i])
        for j in range(2):
            self.assertTrue(s["radj"][j])
        result = match([[0.0, 0.0], [0.0, 0.0]], a, b, 0.3, edges=edges)
        self.assertEqual(result["status"], "infeasible")
        self.assertFalse(result["feasible"])
        self.assertFalse(result["converged"])
        self.assertIsNone(result["plan"])
        w = result["witness"]
        self.assertEqual(w["sources"], [0])
        self.assertEqual(w["targets"], [0])  # full reachable set of {0}
        self.assertAlmostEqual(w["source_mass"], 0.9, places=14)
        self.assertAlmostEqual(w["target_mass"], 0.5, places=14)
        self.assertGreater(w["mass_gap"], 0.0)
        # Recomputable directly from the inputs.
        self.assertEqual(w["source_mass"], fsum(w["sources"], a))
        self.assertEqual(w["target_mass"], fsum(w["targets"], b))
        # The whole graph is one component whose totals look equal, yet the
        # subset violates Hall -- component balance alone is insufficient.
        whole = [c for c in result["components"] if c["sources"] == [0, 1]][0]
        self.assertTrue(whole["balanced"])

    def test_empty_support_witness(self):
        a, b = [0.25, 0.75], [0.4, 0.6]
        result = match([[0.0, 1.0], [1.0, 0.0]], a, b, 0.3, edges=[])
        self.assertEqual(result["status"], "infeasible")
        w = result["witness"]
        self.assertEqual(sorted(w["sources"]), [0, 1])
        self.assertEqual(w["targets"], [])
        self.assertAlmostEqual(w["source_mass"], 1.0, places=12)
        self.assertEqual(w["target_mass"], 0.0)
        self.assertEqual(w["source_mass"], fsum(w["sources"], a))
        self.assertEqual(w["target_mass"], fsum(w["targets"], b))

    def test_witness_targets_are_full_closure_random(self):
        import random
        rng = random.Random(2024)
        for trial in range(60):
            n, m = rng.randint(2, 6), rng.randint(2, 6)
            a = [rng.random() + 0.05 for _ in range(n)]
            b = [rng.random() + 0.05 for _ in range(m)]
            scale = math.fsum(a) / math.fsum(b)
            b = [v * scale for v in b]
            edges = []
            for i in range(n):
                for j in range(m):
                    if rng.random() < 0.55:
                        edges.append((i, j))
            # Guarantee every vertex at least one edge sometimes; but keep the
            # possibility of isolated nodes too.
            if trial % 3 == 0:
                edges.append((rng.randrange(n), rng.randrange(m)))
            result = match([[rng.random() for _ in range(m)] for _ in range(n)],
                            a, b, 0.3, edges=edges)
            w = result["witness"]
            if w is None:
                # Feasible: exhaustive Hall check over all source subsets.
                s = normalize_support(n, m, edges=edges)
                violation = False
                for mask in range(1, 1 << n):
                    S = [i for i in range(n) if mask >> i & 1]
                    N = sorted({j for i in S for j in s["adj"][i]})
                    if fsum(S, a) > fsum(N, b) + 1e-10 * max(1.0, math.fsum(a)):
                        violation = True
                self.assertFalse(violation, msg="trial %d hidden Hall violation" % trial)
                assert_marginals(self, result, a, b, tol=1e-7)
            else:
                S, N = w["sources"], w["targets"]
                s = normalize_support(n, m, edges=edges)
                closure = sorted({j for i in S for j in s["adj"][i]})
                self.assertEqual(N, closure, msg="trial %d reachable closure" % trial)
                self.assertEqual(w["source_mass"], fsum(S, a))
                self.assertEqual(w["target_mass"], fsum(N, b))
                self.assertGreater(w["source_mass"], w["target_mass"])
                self.assertGreater(w["exact_gap"], 0.0)
                # Independent exhaustive Hall oracle must agree that this S
                # (or some subset) violates.
                self.assertGreater(fsum(S, a), fsum(N, b) + 1e-12)

    def test_near_saturated_infeasible_tiny_gap(self):
        edges = [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2)]
        a = [0.34, 0.33, 0.33]
        b = [0.339999999, 0.33, 0.330000001]
        result = match([[0.0] * 3 for _ in range(3)], a, b, 0.3, edges=edges)
        self.assertEqual(result["status"], "infeasible")
        w = result["witness"]
        self.assertEqual(w["sources"], [0])
        self.assertEqual(w["targets"], [0])
        self.assertAlmostEqual(w["mass_gap"], 1e-9, delta=1e-12)
        self.assertEqual(w["source_mass"], fsum(w["sources"], a))
        self.assertEqual(w["target_mass"], fsum(w["targets"], b))

    def test_near_saturated_feasible_tiny_slack(self):
        edges = [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2)]
        a = [0.339999999, 0.33, 0.330000001]
        b = [0.34, 0.33, 0.33]
        result = match([[0.0] * 3 for _ in range(3)], a, b, 0.3,
                       edges=edges, tolerance=1e-11)
        self.assertEqual(result["status"], "converged", result)
        assert_marginals(self, result, a, b, tol=1e-7)
        # Source 0 has only edge (0,0), so its whole mass is forced there.
        self.assertAlmostEqual(result["plan"][0][0], a[0], places=12)
        self.assertEqual(result["plan"][0][1], 0.0)
        self.assertEqual(result["plan"][0][2], 0.0)

    def test_witness_with_identity_labels(self):
        a, b = [0.9, 0.1], [0.5, 0.5]
        w = hall_witness(a, b, edges=[(0, 0), (1, 0), (1, 1)],
                         source_ids=["src-alpha", "src-beta"],
                         target_ids=["tgt-0", "tgt-1"])
        self.assertEqual(w["source_ids"], ["src-alpha"])
        self.assertEqual(w["target_ids"], ["tgt-0"])


class DisconnectedComponentTests(unittest.TestCase):
    def test_balanced_blocks_solve_independently(self):
        a = [0.3, 0.2, 0.25, 0.25]
        b = [0.2, 0.3, 0.3, 0.2]
        edges = [(0, 0), (0, 1), (1, 0), (1, 1),
                 (2, 2), (2, 3), (3, 2), (3, 3)]
        cost = [[float(abs(i - j)) for j in range(4)] for i in range(4)]
        result = solve_edges(cost, a, b, edges, 0.3, tolerance=1e-11)
        self.assertEqual(result["status"], "converged", result)
        assert_marginals(self, result, a, b, tol=1e-8)
        # Cross-component edges are forbidden and exactly zero.
        for i in range(4):
            for j in range(4):
                if (i, j) not in edges:
                    self.assertEqual(result["plan"][i][j], 0.0)
        comps = result["components"]
        self.assertEqual(len(comps), 2)
        self.assertTrue(all(c["exact_balanced"] for c in comps))
        self.assertEqual([c["sources"] for c in comps], [[0, 1], [2, 3]])
        self.assertEqual([c["targets"] for c in comps], [[0, 1], [2, 3]])
        # Each block agrees with an independent reference restricted to it.
        for si, sj in (([0, 1], [0, 1]), ([2, 3], [2, 3])):
            sub_cost = [[cost[i][j] for j in sj] for i in si]
            sub_a = [a[i] for i in si]
            sub_b = [b[j] for j in sj]
            sub_allowed = [[True] * len(sj) for _ in si]
            ref, res, _ = reference_sinkhorn(sub_cost, sub_a, sub_b, sub_allowed)
            self.assertLess(res, 1e-9)
            for k, i in enumerate(si):
                for l, j in enumerate(sj):
                    self.assertAlmostEqual(result["plan"][i][j], ref[k][l],
                                           places=7)

    def test_three_singleton_diagonal_components(self):
        a = [0.2, 0.3, 0.5]
        b = [0.2, 0.3, 0.5]
        edges = [(0, 0), (1, 1), (2, 2)]
        result = match([[0.0, 5.0, 5.0], [5.0, 0.0, 5.0], [5.0, 5.0, 0.0]],
                       a, b, 0.3, edges=edges)
        self.assertEqual(result["status"], "converged")
        for i in range(3):
            self.assertAlmostEqual(result["plan"][i][i], a[i], places=12)
            for j in range(3):
                if i != j:
                    self.assertEqual(result["plan"][i][j], 0.0)
        self.assertEqual(len(result["components"]), 3)
        self.assertTrue(all(c["exact_balanced"] for c in result["components"]))


class ForbiddenExactZeroTests(unittest.TestCase):
    def test_forbidden_entries_are_exactly_zero(self):
        row = fixture(7, 5, seed=18)
        cost = distances(row)
        forbidden = [(0, 0), (1, 2), (2, 1), (3, 3), (6, 4)]
        result = solve_forbidden(cost, row["a"], row["b"], forbidden,
                                 row["epsilon"], tolerance=1e-11)
        self.assertEqual(result["status"], "converged", result)
        assert_marginals(self, result, row["a"], row["b"], tol=1e-8)
        for i, j in forbidden:
            self.assertIsInstance(result["plan"][i][j], float)
            self.assertEqual(result["plan"][i][j], 0.0)
        # Every non-forbidden entry is a finite non-negative number.
        forbidden_set = set(forbidden)
        for i in range(7):
            for j in range(5):
                p = result["plan"][i][j]
                self.assertGreaterEqual(p, 0.0)
                self.assertTrue(math.isfinite(p))
                if (i, j) not in forbidden_set:
                    self.assertGreater(p, 0.0)

    def test_forbidden_and_complement_edges_identical(self):
        row = fixture(5, 4, seed=4)
        cost = distances(row)
        forbidden = [(0, 1), (2, 3), (4, 0)]
        r1 = solve_forbidden(cost, row["a"], row["b"], forbidden, 0.3)
        edges = [(i, j) for i in range(5) for j in range(4)
                 if (i, j) not in set(forbidden)]
        r2 = solve_edges(cost, row["a"], row["b"], edges, 0.3)
        self.assertEqual(r1["status"], r2["status"], "converged")
        for i in range(5):
            for j in range(4):
                self.assertEqual(r1["plan"][i][j], r2["plan"][i][j])

    def test_finite_large_cost_does_not_replace_forbidden(self):
        # Same 2x2 problem: one pair carries a merely large finite penalty.
        a = b = [0.5, 0.5]
        cost = [[0.0, 0.0], [0.0, 0.0]]
        cost[0][0] = 40.0  # epsilon 0.3 -> exponent ~ -133: tiny but nonzero
        dense = solve(cost, a, b, 0.3)
        self.assertGreater(dense["plan"][0][0], 0.0)
        self.assertLess(dense["plan"][0][0], 1e-20)
        # Explicit forbidden edge: structural exact zero and same marginals.
        masked = match(cost, a, b, 0.3, forbidden=[(0, 0)], tolerance=1e-11)
        self.assertEqual(masked["status"], "converged", masked)
        self.assertEqual(masked["plan"][0][0], 0.0)
        assert_marginals(self, masked, a, b, tol=1e-9)
        # The old dense formulation can never report structural infeasibility,
        # whereas the explicit entry certifies it on a witness.
        infeasible = match(cost, [0.9, 0.1], [0.5, 0.5], 0.3,
                           edges=[(0, 1), (1, 0), (1, 1)])
        self.assertEqual(infeasible["status"], "infeasible")
        self.assertIsNotNone(infeasible["witness"])


class ReferenceConsistencyTests(unittest.TestCase):
    def test_pinned_seed18_24x20_all_allowed_matches_reference(self):
        row = fixture(24, 20, seed=18)
        self.assertEqual(len(row["x"]), 24)
        self.assertEqual(len(row["y"]), 20)
        self.assertEqual(len(row["x"][0]), 2)
        self.assertEqual(row["epsilon"], 0.3)
        cost = distances(row)
        result = match(cost, row["a"], row["b"], 0.3)
        self.assertEqual(result["status"], "converged", result)
        self.assertEqual(result["solver"], "native_sinkhorn")
        assert_marginals(self, result, row["a"], row["b"], tol=1e-8)
        ref, ref_res, ref_it = reference_sinkhorn(
            cost, row["a"], row["b"], [[True] * 20 for _ in range(24)],
            epsilon=0.3, limit=20000, tol=1e-12)
        self.assertLess(ref_res, 1e-9, msg="reference did not converge: %r" % ref_res)
        max_plan_diff = max(abs(result["plan"][i][j] - ref[i][j])
                            for i in range(24) for j in range(20))
        self.assertLessEqual(max_plan_diff, 1e-7, msg="plan diff %r" % max_plan_diff)
        # Objective recomputed from the returned plan must match the reported
        # value and the reference objective within the contract.
        obj = math.fsum(cost[i][j] * result["plan"][i][j]
                        + 0.3 * result["plan"][i][j]
                        * (math.log(result["plan"][i][j]) - 1.0)
                        for i in range(24) for j in range(20)
                        if result["plan"][i][j] > 0)
        self.assertAlmostEqual(obj, result["value"], places=12)
        ref_obj = math.fsum(cost[i][j] * ref[i][j]
                            + 0.3 * ref[i][j] * (math.log(ref[i][j]) - 1.0)
                            for i in range(24) for j in range(20) if ref[i][j] > 0)
        self.assertLess(abs(obj - ref_obj), 1e-7)

    def test_explicit_all_edges_matches_dense_solve(self):
        row = fixture(10, 8, seed=18)
        cost = distances(row)
        edges = [[i, j] for i in range(10) for j in range(8)]
        via_edges = match(cost, row["a"], row["b"], 0.3, edges=edges)
        dense = solve(cost, row["a"], row["b"], 0.3)
        self.assertEqual(via_edges["status"], "converged")
        for i in range(10):
            for j in range(8):
                self.assertAlmostEqual(via_edges["plan"][i][j],
                                       dense["plan"][i][j], places=10)

    def test_random_masked_plans_match_reference_and_native_mask(self):
        import random
        rng = random.Random(31)
        oracle_checks = 0
        native_checks = 0
        boundary_cases = 0
        for trial in range(24):
            n, m = rng.randint(3, 8), rng.randint(3, 8)
            a = [1.0 / n] * n
            b = [1.0 / m] * m
            allowed = [[rng.random() < 0.7 for _ in range(m)] for _ in range(n)]
            for i in range(n):
                allowed[i][rng.randrange(m)] = True
            for j in range(m):
                allowed[rng.randrange(n)][j] = True
            edges = [(i, j) for i in range(n) for j in range(m) if allowed[i][j]]
            cost = [[rng.random() * 1.5 for _ in range(m)] for _ in range(n)]
            result = solve_masked(cost, a, b, 0.3, allowed=allowed, tolerance=1e-10)
            if result["status"] != "converged":
                continue  # random support may be Hall-infeasible
            assert_marginals(self, result, a, b, tol=1e-7)
            # Objective must be recomputable from the returned plan.
            obj = math.fsum(cost[i][j] * result["plan"][i][j]
                            + 0.3 * result["plan"][i][j]
                            * (math.log(result["plan"][i][j]) - 1.0)
                            for i in range(n) for j in range(m)
                            if result["plan"][i][j] > 0)
            self.assertAlmostEqual(obj, result["value"], places=10)
            ref, ref_res, _ = reference_sinkhorn(cost, a, b, allowed, 0.3,
                                                limit=120000, tol=1e-12)
            if ref_res <= 1e-9:
                diff = max(abs(result["plan"][i][j] - ref[i][j])
                           for i in range(n) for j in range(m))
                self.assertLessEqual(diff, 1e-7,
                                     msg="trial %d diff %r ref_res %r"
                                         % (trial, diff, ref_res))
                oracle_checks += 1
            else:
                # Sparse tree-like supports can force some allowed edges to
                # exactly zero; plain Sinkhorn then converges only at infinity.
                # The dedicated analytic test below covers those cases exactly.
                boundary_cases += 1
            support = normalize_support(n, m, allowed=allowed)
            native = _native_masked(cost, a, b, support, 0.3, 60000, 1e-11)
            self.assertIsNotNone(native)
            if native["converged"] and native["residual"] <= 1e-9:
                ndiff = max(abs(result["plan"][i][j] - native["plan"][i][j])
                            for i in range(n) for j in range(m))
                self.assertLessEqual(ndiff, 1e-7,
                                     msg="native trial %d diff %r" % (trial, ndiff))
                native_checks += 1
        self.assertGreaterEqual(oracle_checks, 14)
        self.assertGreaterEqual(native_checks, 10)
        # Deterministic seed must exercise at least one boundary/zero-edge case.
        self.assertGreaterEqual(boundary_cases, 1)

    def test_structural_zero_allowed_edges_tree(self):
        # 3x3 tree support with uniform marginals.  Its unique feasible flow
        # puts exactly zero on allowed edges (1,1) and (2,0); this is the
        # "zero edge" check: the solver must recover the analytic coupling,
        # not leave Sinkhorn-style residue above the 1e-7 contract.
        allowed = [[False, True, False],
                   [True, True, False],
                   [True, False, True]]
        edges = [(i, j) for i in range(3) for j in range(3) if allowed[i][j]]
        a = b = [1.0 / 3] * 3
        result = match([[0.0] * 3 for _ in range(3)], a, b, 0.3,
                       edges=edges, tolerance=1e-10)
        self.assertEqual(result["status"], "converged", result)
        expected = [[0.0, 1 / 3, 0.0],
                    [1 / 3, 0.0, 0.0],
                    [0.0, 0.0, 1 / 3]]
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(result["plan"][i][j], expected[i][j],
                                       delta=1e-7)
        self.assertLess(abs(result["plan"][1][1]), 1e-7)
        self.assertLess(abs(result["plan"][2][0]), 1e-7)
        assert_marginals(self, result, a, b, tol=1e-7)

    def test_analytic_tree_coupling(self):
        # Tree support with a near-zero forced flow: the feasible polytope is a
        # single point, so the entropy solution is analytically known.
        d = 1e-7
        cost = [[0.0, 0.0], [0.0, 0.0]]
        a = [0.5 - d, 0.5 + d]
        b = [0.5, 0.5]
        result = match(cost, a, b, 0.3, edges=[(0, 0), (1, 0), (1, 1)],
                       tolerance=1e-12)
        self.assertEqual(result["status"], "converged", result)
        self.assertAlmostEqual(result["plan"][0][0], a[0], places=12)
        self.assertAlmostEqual(result["plan"][1][0], d, places=10)
        self.assertAlmostEqual(result["plan"][1][1], 0.5, places=12)
        self.assertEqual(result["plan"][0][1], 0.0)


class StatusSeparationTests(unittest.TestCase):
    def test_iteration_limit_is_unconverged_not_infeasible(self):
        row = fixture(6, 5, seed=18)
        cost = distances(row)
        # Complete support + one iteration: native kernel cannot finish.
        result = match(cost, row["a"], row["b"], 0.3, limit=1)
        self.assertEqual(result["status"], "unconverged")
        self.assertFalse(result["converged"])
        self.assertTrue(result["feasible"])
        self.assertIsNone(result["witness"])
        self.assertIsNotNone(result["plan"])
        self.assertGreater(result["residual"], 1e-6)

    def test_infeasible_stays_infeasible_with_generous_limit(self):
        result = match([[0.0]], [1.0], [1.0], 0.3, edges=[], limit=10000)
        self.assertEqual(result["status"], "infeasible")
        self.assertFalse(result["converged"])
        self.assertIsNotNone(result["witness"])

    def test_strict_entry_raises_with_witness(self):
        with self.assertRaises(InfeasibleMatchError) as ctx:
            match([[0.0, 0.0], [0.0, 0.0]], [0.9, 0.1],
                  [0.5, 0.5], 0.3,
                  edges=[(0, 0), (1, 0), (1, 1)],
                  raise_on_infeasible=True)
        self.assertEqual(ctx.exception.witness["sources"], [0])
        # The forbidden-edge wrapper supports the same strict mode.
        with self.assertRaises(InfeasibleMatchError) as ctx2:
            solve_forbidden([[0.0, 0.0], [0.0, 0.0]], [0.9, 0.1], [0.5, 0.5],
                            [(0, 1), (0, 0)], 0.3, raise_on_infeasible=True)
        self.assertIsNotNone(ctx2.exception.witness)

    def test_invalid_inputs_still_raise(self):
        with self.assertRaises(ValueError):
            match([[0.0, 1.0]], [0.5], [0.5, 0.5])  # shape
        with self.assertRaises(ValueError):
            match([[0.0, 1.0], [1.0, 0.0]], [0.0, 1.0], [0.5, 0.5])
        with self.assertRaises(ValueError):
            match([[0.0, 1.0], [1.0, 0.0]], [0.3, 0.3], [0.5, 0.5])  # totals
        with self.assertRaises(ValueError):
            match([[float("nan"), 1.0], [1.0, 0.0]], [0.5, 0.5], [0.5, 0.5])
        with self.assertRaises(ValueError):
            match([[0.0, 1.0], [1.0, 0.0]], [0.5, 0.5], [0.5, 0.5], epsilon=0)
        with self.assertRaises(ValueError):
            match([[0.0, 1.0], [1.0, 0.0]], [0.5, 0.5], [0.5, 0.5],
                  edges=[(0, 0)], forbidden=[(1, 1)])

    def test_classic_solve_result_shape_unchanged(self):
        result = solve([[0.0, 0.0], [0.0, 0.0]], [0.25, 0.75], [0.4, 0.6])
        for key in ("plan", "value", "source_potential", "target_potential",
                    "converged", "iterations", "residual"):
            self.assertIn(key, result)
        self.assertNotIn("status", result)
        self.assertTrue(result["converged"])

    def test_solve_kwargs_route_to_support_entry(self):
        result = solve([[0.0, 0.0], [0.0, 0.0]], [0.9, 0.1], [0.5, 0.5],
                       0.3, edges=[(0, 0), (1, 0), (1, 1)])
        self.assertEqual(result["status"], "infeasible")
        self.assertIsNotNone(result["witness"])


class RecordAndCliTests(unittest.TestCase):
    def _write_records(self, directory):
        records = []
        r = fixture(6, 4, seed=18)
        r["forbidden"] = [[0, 0], [2, 1], [5, 3]]
        r["source_ids"] = ["s%d" % i for i in range(6)]
        r["target_ids"] = ["t%d" % j for j in range(4)]
        records.append(r)
        bad = fixture(3, 2, seed=9)
        bad["id"] = "hall-witness"
        bad["edges"] = [[0, 0], [1, 0]]  # source 2 has no allowed edge
        records.append(bad)
        dup = fixture(3, 3, seed=21)
        dup["id"] = "dup-edges"
        dup["edges"] = [[0, 0], [0, 0], [1, 1], [2, 2]]
        records.append(dup)
        path = Path(directory) / "match.ndjson"
        with path.open("w", encoding="utf-8") as handle:
            for rec in records:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return path, records

    def test_reader_chunk_cuts_with_edge_records(self):
        rec = json.dumps(fixture(2, 3, seed=2), ensure_ascii=False)
        obj = fixture(2, 3, seed=2)
        obj["edges"] = [[0, 0], [0, 1], [1, 2]]
        raw = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
        for cut in range(len(raw) + 1):
            parser = Reader()
            got = parser.feed(raw[:cut]) + parser.feed(raw[cut:], True)
            self.assertEqual(len(got), 1)
            self.assertEqual(got[0]["edges"], obj["edges"])
        self.assertIsInstance(rec, str)

    def test_match_record_and_witness_recompute(self):
        with tempfile.TemporaryDirectory() as directory:
            path, records = self._write_records(directory)
            parsed = []
            with path.open("rb") as handle:
                data = handle.read()
            parser = Reader()
            parsed = parser.feed(data, final=True)
            self.assertEqual(len(parsed), 3)
            for rec in parsed:
                result = match_record(rec)
                self.assertEqual(result["id"], rec["id"])
                # Every result is strict-JSON serializable (no NaN/Fraction).
                json.dumps(result, allow_nan=False)
            infeasible = match_record(parsed[1])
            self.assertEqual(infeasible["status"], "infeasible")
            w = infeasible["witness"]
            src_rec = parsed[1]
            self.assertEqual(w["source_mass"],
                             math.fsum(src_rec["a"][i] for i in w["sources"]))
            self.assertEqual(w["target_mass"],
                             math.fsum(src_rec["b"][j] for j in w["targets"]))
            self.assertGreater(w["source_mass"], w["target_mass"])
            feasible = match_record(parsed[0])
            self.assertEqual(feasible["status"], "converged", feasible)
            for i, j in parsed[0]["forbidden"]:
                self.assertEqual(feasible["plan"][i][j], 0.0)
            dup_result = match_record(parsed[2])
            self.assertEqual(dup_result["support"]["duplicate_count"], 1)
            self.assertEqual(dup_result["status"], "converged")

    def test_cli_match_subcommand(self):
        with tempfile.TemporaryDirectory() as directory:
            path, records = self._write_records(directory)
            env = dict(os.environ)
            proc = subprocess.run(
                [sys.executable, str(ROOT / "masslab.py"), "match", str(path),
                 "--chunk", "13"],
                capture_output=True, text=True, cwd=str(ROOT), env=env, timeout=60)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            out = json.loads(proc.stdout)
            self.assertEqual(len(out), 3)
            by_id = {r["id"]: r for r in out}
            self.assertEqual(by_id["case-18"]["status"], "converged")
            self.assertEqual(by_id["hall-witness"]["status"], "infeasible")
            w = by_id["hall-witness"]["witness"]
            src_rec = records[1]
            self.assertAlmostEqual(
                w["source_mass"], math.fsum(src_rec["a"][i] for i in w["sources"]),
                places=14)
            self.assertAlmostEqual(
                w["target_mass"], math.fsum(src_rec["b"][j] for j in w["targets"]),
                places=14)
            self.assertGreater(w["source_mass"], w["target_mass"])
            self.assertEqual(by_id["dup-edges"]["support"]["duplicate_count"], 1)

    def test_duplicate_json_key_still_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.ndjson"
            path.write_text('{"id":"a","id":"b","x":[[0]],"y":[[0]],'
                           '"a":[1],"b":[1],"epsilon":0.3}\n', encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(ROOT / "masslab.py"), "match", str(path)],
                capture_output=True, text=True, cwd=str(ROOT), timeout=30)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("duplicate key", proc.stderr)


class PerformanceContractTests(unittest.TestCase):
    def test_seed18_24x20_three_round_median_under_90_45_ms(self):
        row = fixture(24, 20, seed=18)
        cost = distances(row)
        # One warm-up (library load / allocator), then exactly three measured
        # solving rounds as specified.
        warm = match(cost, row["a"], row["b"], 0.3)
        self.assertEqual(warm["status"], "converged")
        times_ms = []
        for _ in range(3):
            start = time.perf_counter_ns()
            result = match(cost, row["a"], row["b"], 0.3)
            times_ms.append((time.perf_counter_ns() - start) / 1e6)
            self.assertEqual(result["status"], "converged")
        median_ms = statistics_median(times_ms)
        print("\n[perf] seed=18 24x20 eps=0.3 rounds(ms)=%s median=%.4f ms "
              "limit=90.45 ms" % ([round(t, 4) for t in times_ms], median_ms))
        self.assertLessEqual(median_ms, 90.45,
                             msg="median %.4f ms exceeds 90.45 ms" % median_ms)


def statistics_median(values):
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


if __name__ == "__main__":
    unittest.main(verbosity=2)
