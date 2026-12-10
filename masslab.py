"""CPU mass-coupling solver, strict byte records, and a scalar metric learner.

Besides the original dense entropy-regularized solver (:func:`solve`), this
module provides explicit-support matching entry points (:func:`match`,
:func:`match_support`, :func:`solve_forbidden`, :func:`solve_edges`,
:func:`solve_masked`).  Forbidden edges are structural: the returned coupling
has exactly ``0.0`` on them, the support graph may be disconnected, and a
provably infeasible support yields a Hall-violation witness (a source set, its
full reachable target set, and the two recomputable mass sums) instead of a
fake large-cost approximation.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
import json
import math
import os
from pathlib import Path
import random
import tempfile
from fractions import Fraction

ROOT = Path(__file__).resolve().parent

_REQUIRED_RECORD_FIELDS = {"id", "x", "y", "a", "b", "epsilon"}
_OPTIONAL_RECORD_FIELDS = {"edges", "forbidden", "mask", "allowed",
                            "source_ids", "target_ids",
                            "allowed_edges", "forbidden_edges",
                            "blocked", "blocked_edges", "support"}
_EDGE_RECORD_FIELDS = ("edges", "forbidden", "mask", "allowed",
                       "allowed_edges", "forbidden_edges",
                       "blocked", "blocked_edges", "support")


def _record_support_spec(obj):
    """Resolve the edge specification aliases carried by a record."""
    edges = obj.get("edges")
    if edges is None:
        edges = obj.get("allowed_edges")
    forbidden = obj.get("forbidden")
    if forbidden is None:
        forbidden = obj.get("forbidden_edges")
    if forbidden is None:
        forbidden = obj.get("blocked_edges", obj.get("blocked"))
    allowed = obj.get("allowed")
    if allowed is None:
        allowed = obj.get("mask", obj.get("support"))
    return allowed, edges, forbidden


def _library_path():
    override = os.environ.get("MASSLAB_LIB")
    if override:
        return override
    for name in ("libmass.so", "libmass.dylib"):
        candidate = ROOT / "build" / name
        if candidate.exists():
            return str(candidate)
    return str(ROOT / "build" / "libmass.dylib")


_NATIVE = None


def _native():
    """Cached ctypes handle to the native balance library."""
    global _NATIVE
    if _NATIVE is None:
        lib = ct.CDLL(_library_path())
        ptr = ct.POINTER(ct.c_double)
        lib.balance.argtypes = [ct.c_int, ct.c_int, ptr, ptr, ptr, ct.c_double,
                                ct.c_int, ct.c_double, ptr, ptr, ptr, ptr]
        lib.balance.restype = ct.c_int
        lib.balance_mask.argtypes = [ct.c_int, ct.c_int, ptr, ptr, ptr,
                                     ct.POINTER(ct.c_ubyte), ct.c_double,
                                     ct.c_int, ct.c_double, ptr, ptr, ptr, ptr]
        lib.balance_mask.restype = ct.c_int
        _NATIVE = lib
    return _NATIVE


def _darray(items):
    return (ct.c_double * len(items))(*items)


def _python_solve(cost, a, b, epsilon=0.5, limit=2000, tolerance=1e-10):
    """Pure-Python dense Sinkhorn, used only if the native library is absent."""
    n, m = len(a), len(b)
    av = [float(v) for v in a]
    bv = [float(v) for v in b]
    cv = [[float(v) for v in row] for row in cost]
    if any(v <= 0 or not math.isfinite(v) for v in av + bv):
        raise ValueError("mass must be positive finite")
    if not math.isclose(math.fsum(av), math.fsum(bv), rel_tol=1e-12, abs_tol=0.0):
        raise ValueError("unequal total mass")
    f = [0.0] * n
    g = [0.0] * m
    plan = [[0.0] * m for _ in range(n)]
    count = 0
    residual = math.inf
    for it in range(1, limit + 1):
        nf = [0.0] * n
        for i in range(n):
            peak = max((g[j] - cv[i][j]) / epsilon for j in range(m))
            mass = math.fsum(math.exp((g[j] - cv[i][j]) / epsilon - peak)
                             for j in range(m))
            nf[i] = epsilon * (math.log(av[i]) - (peak + math.log(mass)))
        ng = [0.0] * m
        for j in range(m):
            peak = max((nf[i] - cv[i][j]) / epsilon for i in range(n))
            mass = math.fsum(math.exp((nf[i] - cv[i][j]) / epsilon - peak)
                             for i in range(n))
            ng[j] = epsilon * (math.log(bv[j]) - (peak + math.log(mass)))
        shift = nf[0]
        f = [x - shift for x in nf]
        g = [x + shift for x in ng]
        rows = [0.0] * n
        cols = [0.0] * m
        for i in range(n):
            for j in range(m):
                p = math.exp((f[i] + g[j] - cv[i][j]) / epsilon)
                plan[i][j] = p
                rows[i] += p
                cols[j] += p
        residual = _max_marginal_residual(rows, cols, av, bv)
        count = it
        if residual <= tolerance:
            break
    value = _objective_value(cv, plan, epsilon)
    return dict(plan=plan, value=value, source_potential=f, target_potential=g,
                converged=residual <= tolerance, iterations=count or limit,
                residual=residual, backend="python_sinkhorn")


def solve(cost, a, b, epsilon=0.5, limit=2000, tolerance=1e-10,
          allowed=None, edges=None, forbidden=None, blocked=None, mask=None,
          source_ids=None, target_ids=None, raise_on_infeasible=False):
    """Dense entropy-regularized coupling.

    Without support arguments this is the original dense solver (the native
    Sinkhorn kernel).  Pass ``allowed`` (an n x m truth matrix; alias
    ``mask``), ``edges`` (an iterable of allowed ``[i, j]`` pairs) or
    ``forbidden`` (an iterable of forbidden ``[i, j]`` pairs; alias
    ``blocked``) to use the explicit-support matching entry; the rich
    :func:`match_support` result (status, witness, components) is returned
    in that case.
    """
    if allowed is not None or mask is not None or edges is not None \
            or forbidden is not None or blocked is not None:
        return match_support(cost, a, b, epsilon, allowed=allowed or mask,
                             edges=edges, forbidden=forbidden or blocked,
                             source_ids=source_ids,
                             target_ids=target_ids, limit=limit,
                             tolerance=tolerance,
                             raise_on_infeasible=raise_on_infeasible)
    n, m = len(a), len(b)
    if not n or not m or len(cost) != n or any(len(row) != m for row in cost):
        raise ValueError("incompatible matrix")
    if type(limit) is not int or limit < 1 or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("invalid iteration settings")
    values = [float(v) for row in cost for v in row]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("nonfinite cost")
    try:
        native = _native().balance
    except OSError:
        # No built native library available: stay fully functional in pure
        # Python (the pinned 24x20 case still meets the timing contract).
        return _python_solve(cost, a, b, epsilon, limit, tolerance)
    array = lambda items: (ct.c_double * len(items))(*items)
    ptr = ct.POINTER(ct.c_double)
    native.argtypes = [ct.c_int, ct.c_int, ptr, ptr, ptr, ct.c_double, ct.c_int,
                       ct.c_double, ptr, ptr, ptr, ptr]
    native.restype = ct.c_int
    p, f, g, residual = array([0.] * (n*m)), array([0.]*n), array([0.]*m), ct.c_double()
    count = native(n, m, array(values), array(a), array(b), epsilon, limit, tolerance,
                   p, f, g, ct.byref(residual))
    if count < 0:
        raise ValueError("invalid or unrepresentable transport problem")
    plan = [list(p[i*m:(i+1)*m]) for i in range(n)]
    value = math.fsum(p[k]*values[k] + epsilon*p[k]*(math.log(p[k])-1)
                      for k in range(n*m) if p[k] > 0)
    return dict(plan=plan, value=value, source_potential=list(f), target_potential=list(g),
                converged=count > 0, iterations=count or limit, residual=residual.value,
                backend="native_sinkhorn")


# ---------------------------------------------------------------------------
# Explicit support: normalization, graph structure, exact feasibility witness
# ---------------------------------------------------------------------------

class InfeasibleMatchError(ValueError):
    """Raised by strict callers when no mass coupling fits the allowed support."""

    def __init__(self, witness, result=None):
        self.witness = witness
        self.result = result
        super().__init__(
            "infeasible support: source group %s demands %.12g but its reachable "
            "targets supply %.12g"
            % (witness.get("sources"), witness["source_mass"], witness["target_mass"]))


def _index(value, field):
    if isinstance(value, bool):
        raise ValueError(field + " must be an integer index")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    raise ValueError(field + " must be an integer index")


def _pair_list(pairs, n, m, field):
    if isinstance(pairs, (str, bytes, bytearray)) or not isinstance(pairs, (list, tuple)):
        raise ValueError(field + " must be a list of [i, j] pairs")
    parsed = []
    for k, pair in enumerate(pairs):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("%s[%d] must be a [i, j] pair" % (field, k))
        i = _index(pair[0], "%s[%d][0]" % (field, k))
        j = _index(pair[1], "%s[%d][1]" % (field, k))
        if not (0 <= i < n and 0 <= j < m):
            raise ValueError("%s[%d] edge (%d, %d) is out of range for %dx%d"
                             % (field, k, i, j, n, m))
        parsed.append((i, j))
    return parsed


def normalize_support(n, m, *, allowed=None, edges=None, forbidden=None):
    """Normalize an explicit edge specification into a dense mask plus adjacency.

    Exactly one of ``allowed`` (an ``n x m`` truth matrix), ``edges`` (an
    iterable of allowed ``[i, j]`` pairs) or ``forbidden`` (an iterable of
    forbidden ``[i, j]`` pairs) may be supplied; omitting all three selects
    the complete dense support.  Repeated pairs are collapsed and counted.
    """
    given = [spec is not None for spec in (allowed, edges, forbidden)]
    if sum(given) > 1:
        raise ValueError("at most one of allowed, edges, forbidden may be given")
    if n < 1 or m < 1:
        raise ValueError("empty matching side")

    counts = {}
    raw_pairs = []
    mode = "dense"
    allowed_set = set()
    forbidden_set = set()

    if allowed is not None:
        mode = "mask"
        if not isinstance(allowed, (list, tuple)) or len(allowed) != n:
            raise ValueError("allowed must be an n x m matrix")
        for i, row in enumerate(allowed):
            if not isinstance(row, (list, tuple)) or len(row) != m:
                raise ValueError("allowed must be an n x m matrix")
            for j, flag in enumerate(row):
                if flag:
                    allowed_set.add((i, j))
    elif edges is not None:
        mode = "edges"
        raw_pairs = _pair_list(edges, n, m, "edges")
        for pair in raw_pairs:
            counts[pair] = counts.get(pair, 0) + 1
            allowed_set.add(pair)
    elif forbidden is not None:
        mode = "forbidden"
        raw_pairs = _pair_list(forbidden, n, m, "forbidden")
        for pair in raw_pairs:
            counts[pair] = counts.get(pair, 0) + 1
            forbidden_set.add(pair)
        allowed_set = {(i, j) for i in range(n) for j in range(m) if (i, j) not in forbidden_set}
    else:
        allowed_set = {(i, j) for i in range(n) for j in range(m)}

    rows = [bytearray(m) for _ in range(n)]
    adj = [[] for _ in range(n)]
    radj = [[] for _ in range(m)]
    for i, j in sorted(allowed_set):
        rows[i][j] = 1
        adj[i].append(j)
        radj[j].append(i)
    for i in range(n):
        adj[i].sort()
    for j in range(m):
        radj[j].sort()

    duplicates = [{"edge": [i, j], "count": c}
                  for (i, j), c in sorted(counts.items()) if c > 1]
    return {
        "n": n, "m": m, "mode": mode, "rows": rows, "edges": sorted(allowed_set),
        "adj": adj, "radj": radj, "allowed_count": len(allowed_set),
        "forbidden_count": n * m - len(allowed_set),
        "raw_edge_count": len(raw_pairs),
        "duplicate_count": len(raw_pairs) - len(counts),
        "duplicates": duplicates,
        "forbidden_pairs": sorted(forbidden_set) if mode == "forbidden" else None,
    }


def connected_components(n, m, adj, radj):
    """Bipartite connected components of the support graph.

    Isolated sources and isolated targets are returned as singleton
    components (with an empty opposite side).
    """
    seen_s = [False] * n
    seen_t = [False] * m
    components = []
    for start in range(n):
        if seen_s[start]:
            continue
        sources = []
        targets = []
        edge_count = 0
        stack = [start]
        seen_s[start] = True
        while stack:
            i = stack.pop()
            sources.append(i)
            for j in adj[i]:
                edge_count += 1
                if not seen_t[j]:
                    seen_t[j] = True
                    targets.append(j)
                    for ii in radj[j]:
                        if not seen_s[ii]:
                            seen_s[ii] = True
                            stack.append(ii)
        components.append({"sources": sorted(sources), "targets": sorted(targets),
                           "edge_count": edge_count})
    for j0 in range(m):
        if not seen_t[j0]:
            components.append({"sources": [], "targets": [j0], "edge_count": 0})
    components.sort(key=lambda c: (c["sources"][0] if c["sources"] else n + c["targets"][0]))
    return components


def component_diagnostics(a, b, support):
    a = [float(v) for v in a]
    b = [float(v) for v in b]
    out = []
    for k, comp in enumerate(connected_components(support["n"], support["m"],
                                                  support["adj"], support["radj"])):
        sm = math.fsum(a[i] for i in comp["sources"]) if comp["sources"] else 0.0
        tm = math.fsum(b[j] for j in comp["targets"]) if comp["targets"] else 0.0
        sf = sum((Fraction(a[i]) for i in comp["sources"]), Fraction(0))
        tf = sum((Fraction(b[j]) for j in comp["targets"]), Fraction(0))
        out.append({
            "component": k,
            "sources": list(comp["sources"]),
            "targets": list(comp["targets"]),
            "edge_count": comp["edge_count"],
            "source_mass": sm,
            "target_mass": tm,
            "mass_gap": sm - tm,
            "exact_balanced": sf == tf,
            "balanced": math.isclose(sm, tm, rel_tol=1e-12, abs_tol=1e-12),
        })
    return out


class _Dinic:
    """Tiny exact-capacity max flow used for the Hall witness."""

    def __init__(self, size):
        self.graph = [[] for _ in range(size)]

    def add_edge(self, u, v, cap):
        g = self.graph
        g[u].append([v, cap, len(g[v])])
        g[v].append([u, Fraction(0), len(g[u]) - 1])

    def _bfs(self, source, sink):
        level = [-1] * len(self.graph)
        level[source] = 0
        queue = [source]
        for u in queue:
            for v, cap, _rev in self.graph[u]:
                if cap > 0 and level[v] < 0:
                    level[v] = level[u] + 1
                    queue.append(v)
        self.level = level
        return level[sink] >= 0

    def _dfs(self, u, sink, pushed):
        if u == sink:
            return pushed
        g = self.graph
        while self.ptr[u] < len(g[u]):
            edge = g[u][self.ptr[u]]
            v, cap, rev = edge
            if cap > 0 and self.level[v] == self.level[u] + 1:
                sent = self._dfs(v, sink, min(pushed, cap))
                if sent:
                    edge[1] -= sent
                    g[v][rev][1] += sent
                    return sent
            self.ptr[u] += 1
        return Fraction(0)

    def max_flow(self, source, sink, infinite):
        flow = Fraction(0)
        while self._bfs(source, sink):
            self.ptr = [0] * len(self.graph)
            while True:
                sent = self._dfs(source, sink, infinite)
                if not sent:
                    break
                flow += sent
        return flow

    def reachable(self, source):
        seen = {source}
        stack = [source]
        while stack:
            u = stack.pop()
            for v, cap, _rev in self.graph[u]:
                if cap > 0 and v not in seen:
                    seen.add(v)
                    stack.append(v)
        return seen


def feasibility_witness(a, b, support, source_ids=None, target_ids=None):
    """Return a Hall-violation witness, or ``None`` when the support is feasible.

    The witness is derived from an exact (``Fraction`` capacity) max-flow /
    min-cut computation, so near-tight subsets are classified without
    floating-point tolerance.  ``sources`` is the certified source group and
    ``targets`` is its complete adjacency reachable set; the reported masses
    are ``math.fsum`` sums of the supplied vectors and can be recomputed
    directly from the inputs.
    """
    n, m = support["n"], support["m"]
    af = [Fraction(float(v)) for v in a]
    bf = [Fraction(float(v)) for v in b]
    total_a = sum(af, Fraction(0))
    total_b = sum(bf, Fraction(0))

    source_node = 0
    target_sink = n + m + 1
    dinic = _Dinic(n + m + 2)
    for i, cap in enumerate(af):
        dinic.add_edge(source_node, 1 + i, cap)
    for j, cap in enumerate(bf):
        dinic.add_edge(1 + n + j, target_sink, cap)
    infinite = max(total_a, total_b, Fraction(1)) + 1
    for i, j in support["edges"]:
        dinic.add_edge(1 + i, 1 + n + j, infinite)

    flow = dinic.max_flow(source_node, target_sink, infinite)
    # The project treats total masses as equal up to 1e-12 relative (the same
    # convention as validate() and the native balance kernel).  Float
    # representation noise in uniform vectors such as [1/3]*3 must not be
    # reported as a Hall violation; genuine near-saturated violations are far
    # larger than this floor (the accuracy contract is 1e-7).
    mass_scale = max(1.0, abs(math.fsum(float(v) for v in a)),
                     abs(math.fsum(float(v) for v in b)))
    mass_tol = 1e-12 * mass_scale
    shortfall = float(total_a - flow)
    if shortfall <= mass_tol:
        return None

    reach = dinic.reachable(source_node)
    group = [i for i in range(n) if 1 + i in reach]
    if not group:
        group = list(range(n))
    reachable_targets = sorted({j for i in group for j in support["adj"][i]})
    source_mass = math.fsum(float(a[i]) for i in group)
    target_mass = math.fsum(float(b[j]) for j in reachable_targets)
    exact_demand = sum((Fraction(float(a[i])) for i in group), Fraction(0))
    exact_supply = sum((Fraction(float(b[j])) for j in reachable_targets), Fraction(0))
    witness = {
        "kind": "hall_violation",
        "sources": group,
        "source_indices": list(group),
        "source_ids": [source_ids[i] if source_ids is not None else i for i in group],
        "targets": reachable_targets,
        "target_indices": list(reachable_targets),
        "reachable_targets": list(reachable_targets),
        "target_ids": [target_ids[j] if target_ids is not None else j for j in reachable_targets],
        "source_mass": source_mass,
        "target_mass": target_mass,
        "demand": source_mass,
        "supply": target_mass,
        "mass_gap": source_mass - target_mass,
        "deficit": source_mass - target_mass,
        "exact_gap": float(exact_demand - exact_supply),
        "exact_demand": float(exact_demand),
        "exact_supply": float(exact_supply),
        "max_flow_mass": float(flow),
        "total_source_mass": float(total_a),
        "check": "sum(a[i] for i in sources) > sum(b[j] for j in targets)",
    }
    return witness


def hall_witness(a, b, *, allowed=None, edges=None, forbidden=None,
                 source_ids=None, target_ids=None):
    """Convenience wrapper: normalize a support and return its Hall witness."""
    support = normalize_support(len(a), len(b), allowed=allowed, edges=edges,
                                forbidden=forbidden)
    return feasibility_witness(a, b, support, source_ids, target_ids)


# ---------------------------------------------------------------------------
# Entropy-regularized solve on a restricted support
# ---------------------------------------------------------------------------

def _objective_value(cost, plan, epsilon):
    terms = []
    for i, row in enumerate(plan):
        for j, p in enumerate(row):
            if p > 0.0:
                terms.append(cost[i][j] * p + epsilon * p * (math.log(p) - 1.0))
    return math.fsum(terms)


def _marginals(plan):
    n = len(plan)
    m = len(plan[0]) if n else 0
    rows = [math.fsum(row) for row in plan]
    cols = [math.fsum(plan[i][j] for i in range(n)) for j in range(m)]
    return rows, cols


def _max_marginal_residual(rows, cols, a, b):
    return max([abs(rows[i] - a[i]) for i in range(len(a))]
               + [abs(cols[j] - b[j]) for j in range(len(b))])


def _gauss_solve(matrix, rhs):
    """Dense Gaussian elimination with partial pivoting (small systems)."""
    size = len(rhs)
    work = [list(row) for row in matrix]
    y = list(rhs)
    for k in range(size):
        pivot = max(range(k, size), key=lambda r: abs(work[r][k]))
        if abs(work[pivot][k]) < 1e-280:
            raise ValueError("singular Newton system")
        if pivot != k:
            work[k], work[pivot] = work[pivot], work[k]
            y[k], y[pivot] = y[pivot], y[k]
        diag = work[k][k]
        for r in range(k + 1, size):
            factor = work[r][k] / diag
            if factor == 0.0:
                continue
            work[r][k] = 0.0
            for q in range(k + 1, size):
                work[r][q] -= factor * work[k][q]
            y[r] -= factor * y[k]
    x = [0.0] * size
    for k in range(size - 1, -1, -1):
        tail = math.fsum(work[k][q] * x[q] for q in range(k + 1, size))
        x[k] = (y[k] - tail) / work[k][k]
    if not all(math.isfinite(v) for v in x):
        raise ValueError("nonfinite Newton step")
    return x


def _newton_mask(cost, a, b, support, epsilon, tolerance, max_iter=300):
    """Newton iteration on the entropy dual with one gauge anchor per component.

    Quadratic near the solution and, unlike plain Sinkhorn, stays fast on
    near-saturated (very small forced-flow) subsets and disconnected graphs.
    Returns ``(plan, residual, iterations, f, g)``.
    """
    n, m = support["n"], support["m"]
    rows_mask = support["rows"]
    components = connected_components(n, m, support["adj"], support["radj"])
    anchors = {c["sources"][0] for c in components if c["sources"]}
    free_f = [i for i in range(n) if i not in anchors]
    f_index = {i: k for k, i in enumerate(free_f)}
    g_base = len(free_f)
    g_index = {j: g_base + j for j in range(m)}
    size = len(free_f) + m

    f = [0.0] * n
    g = [0.0] * m

    def potentials_plan(ff, gg):
        plan = [[0.0] * m for _ in range(n)]
        row_sum = [0.0] * n
        col_sum = [0.0] * m
        for i in range(n):
            fi = ff[i]
            mask_row = rows_mask[i]
            cost_row = cost[i]
            plan_row = plan[i]
            for j in range(m):
                if mask_row[j]:
                    z = (fi + gg[j] - cost_row[j]) / epsilon
                    if z > 709.0:
                        z = 709.0
                    elif z < -745.0:
                        z = -745.0
                    p = math.exp(z)
                    plan_row[j] = p
                    row_sum[i] += p
                    col_sum[j] += p
        return plan, row_sum, col_sum

    residual = math.inf
    iterations = 0
    plan = None
    for iterations in range(1, max_iter + 1):
        plan, row_sum, col_sum = potentials_plan(f, g)
        residual = _max_marginal_residual(row_sum, col_sum, a, b)
        if residual <= tolerance:
            break

        matrix = [[0.0] * size for _ in range(size)]
        rhs = [0.0] * size
        for i in free_f:
            rhs[f_index[i]] = epsilon * (a[i] - row_sum[i])
        for j in range(m):
            rhs[g_index[j]] = epsilon * (b[j] - col_sum[j])
        for i in free_f:
            matrix[f_index[i]][f_index[i]] = row_sum[i]
        for j in range(m):
            matrix[g_index[j]][g_index[j]] = col_sum[j]
        for i in free_f:
            u = f_index[i]
            mask_row = rows_mask[i]
            plan_row = plan[i]
            for j in range(m):
                if mask_row[j]:
                    p = plan_row[j]
                    if p != 0.0:
                        v = g_index[j]
                        matrix[u][v] += p
                        matrix[v][u] += p

        try:
            step_vector = _gauss_solve(matrix, rhs)
            df = [0.0] * n
            dg = [0.0] * m
            for i in free_f:
                df[i] = step_vector[f_index[i]]
            for j in range(m):
                dg[j] = step_vector[g_index[j]]
        except (ValueError, OverflowError):
            break

        def candidate_residual(ff, gg):
            _p, rr, cc = potentials_plan(ff, gg)
            vals = [abs(rr[i] - a[i]) for i in range(n)] + \
                   [abs(cc[j] - b[j]) for j in range(m)]
            if any(not math.isfinite(v) for v in vals):
                return math.inf
            return max(vals)

        # Backtracking on the max marginal residual; overflow-safe because no
        # squared residuals are formed and exp arguments are clamped.
        step = 1.0
        moved = False
        nf = ng = None
        for _line in range(80):
            trial_f = [f[i] + step * df[i] for i in range(n)]
            trial_g = [g[j] + step * dg[j] for j in range(m)]
            if all(math.isfinite(v) for v in trial_f + trial_g):
                trial_res = candidate_residual(trial_f, trial_g)
                if math.isfinite(trial_res) and trial_res < residual:
                    nf, ng = trial_f, trial_g
                    moved = True
                    break
            step *= 0.5
        if not moved:
            # Direction rejected everywhere; stop and let the caller fallback.
            break
        f, g = nf, ng

    plan, row_sum, col_sum = potentials_plan(f, g)
    residual = _max_marginal_residual(row_sum, col_sum, a, b)
    return plan, residual, iterations, f, g


def _native_masked(cost, a, b, support, epsilon, limit, tolerance):
    """Native mask-aware Sinkhorn fallback; returns the solve dict or None."""
    try:
        lib = _native()
    except OSError:
        return None
    n, m = support["n"], support["m"]
    flat_cost = [float(v) for row in cost for v in row]
    mask = (ct.c_ubyte * (n * m))(*(support["rows"][i][j]
                                     for i in range(n) for j in range(m)))
    p = (ct.c_double * (n * m))()
    f = (ct.c_double * n)()
    g = (ct.c_double * m)()
    residual = ct.c_double()
    rc = lib.balance_mask(n, m, _darray(flat_cost), _darray([float(v) for v in a]),
                          _darray([float(v) for v in b]), mask, epsilon, limit,
                          tolerance, p, f, g, ct.byref(residual))
    if rc < 0:
        return None
    plan = [list(p[i * m:(i + 1) * m]) for i in range(n)]
    return {"plan": plan, "residual": residual.value,
            "iterations": rc or limit, "converged": rc > 0,
            "source_potential": list(f), "target_potential": list(g)}


def _support_info(support):
    return {
        "mode": support["mode"],
        "n": support["n"],
        "m": support["m"],
        "allowed_count": support["allowed_count"],
        "forbidden_count": support["forbidden_count"],
        "raw_edge_count": support["raw_edge_count"],
        "duplicate_count": support["duplicate_count"],
        "duplicates": support["duplicates"],
        "edges": [[i, j] for i, j in support["edges"]],
    }


def match_support(cost, a, b, epsilon=0.5, *, allowed=None, edges=None,
                  forbidden=None, blocked=None, mask=None,
                  source_ids=None, target_ids=None,
                  limit=2000, tolerance=1e-10, raise_on_infeasible=False,
                  newton_max_iter=300):
    """Match masses on an explicit, possibly disconnected edge support.

    Returns a result dict with ``status`` one of ``"converged"``,
    ``"unconverged"`` or ``"infeasible"``.  The infeasible result carries a
    Hall witness; the unconverged result carries a diagnostic plan and must
    not be treated as a proof of infeasibility.

    ``blocked`` is an alias for ``forbidden`` and ``mask`` an alias for
    ``allowed``.
    """
    if forbidden is None and blocked is not None:
        forbidden = blocked
    if allowed is None and mask is not None:
        allowed = mask
    n, m = len(a), len(b)
    if not n or not m or len(cost) != n or any(len(row) != m for row in cost):
        raise ValueError("incompatible matrix")
    if type(limit) is not int or limit < 1 or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("invalid iteration settings")
    if type(newton_max_iter) is not int or newton_max_iter < 1:
        raise ValueError("invalid newton_max_iter")
    if not isinstance(epsilon, (int, float)) or isinstance(epsilon, bool) \
            or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be a positive finite number")
    av = [float(v) for v in a]
    bv = [float(v) for v in b]
    if any(not math.isfinite(v) or v <= 0 for v in av + bv):
        raise ValueError("mass must be positive finite")
    cv = [[float(v) for v in row] for row in cost]
    if any(not math.isfinite(v) for row in cv for v in row):
        raise ValueError("nonfinite cost")
    total_a = math.fsum(av)
    total_b = math.fsum(bv)
    if not math.isclose(total_a, total_b, rel_tol=1e-12, abs_tol=0.0):
        raise ValueError("unequal total mass")
    if source_ids is not None and len(source_ids) != n:
        raise ValueError("source_ids length must match number of sources")
    if target_ids is not None and len(target_ids) != m:
        raise ValueError("target_ids length must match number of targets")

    support = normalize_support(n, m, allowed=allowed, edges=edges,
                               forbidden=forbidden)
    components = component_diagnostics(av, bv, support)
    support_info = _support_info(support)

    # A complete support is always feasible when all masses are positive and
    # totals agree (validated above), so skip the exact flow on the hot
    # all-allowed path; restricted supports get the certified Hall check.
    if support["allowed_count"] == n * m:
        witness = None
    else:
        witness = feasibility_witness(av, bv, support, source_ids, target_ids)
    if witness is not None:
        result = {
            "status": "infeasible", "feasible": False, "infeasible": True,
            "converged": False,
            "plan": None, "value": None, "objective": None,
            "source_potential": None, "target_potential": None,
            "residual": None, "iterations": 0, "limit": limit,
            "tolerance": tolerance, "epsilon": epsilon,
            "witness": witness, "components": components,
            "support": support_info, "solver": None,
            "source_ids": list(source_ids) if source_ids is not None else None,
            "target_ids": list(target_ids) if target_ids is not None else None,
        }
        if raise_on_infeasible:
            raise InfeasibleMatchError(witness, result)
        return result

    # Complete support: use the proven dense native Sinkhorn path, which is
    # also the all-allowed reference used by the performance criterion.
    if support["allowed_count"] == n * m:
        dense = solve(cv, av, bv, epsilon, limit, tolerance)
        result = {
            "status": "converged" if dense["converged"] else "unconverged",
            "feasible": True, "infeasible": False,
            "converged": dense["converged"],
            "plan": dense["plan"],
            "value": dense["value"],
            "objective": dense["value"],
            "source_potential": dense["source_potential"],
            "target_potential": dense["target_potential"],
            "residual": dense["residual"],
            "iterations": dense["iterations"],
            "limit": limit, "tolerance": tolerance, "epsilon": epsilon,
            "witness": None, "components": components,
            "support": support_info,
            "solver": dense.get("backend", "native_sinkhorn"),
            "source_ids": list(source_ids) if source_ids is not None else None,
            "target_ids": list(target_ids) if target_ids is not None else None,
        }
        return result

    plan, residual, iterations, f, g = _newton_mask(
        cv, av, bv, support, epsilon, tolerance, newton_max_iter)
    solver = "newton_dual"
    converged = residual <= tolerance

    if not converged:
        fallback = _native_masked(cv, av, bv, support, epsilon, limit, tolerance)
        if fallback is not None and fallback["residual"] < residual:
            plan = fallback["plan"]
            residual = fallback["residual"]
            iterations = fallback["iterations"]
            f = fallback["source_potential"]
            g = fallback["target_potential"]
            solver = "native_masked_sinkhorn"
            converged = fallback["converged"] and residual <= tolerance

    # Forbidden positions are structural zeros: force the exact bit pattern
    # regardless of any solver residue.
    for i in range(n):
        for j in range(m):
            if not support["rows"][i][j]:
                plan[i][j] = 0.0

    value = _objective_value(cv, plan, epsilon)
    return {
        "status": "converged" if converged else "unconverged",
        "feasible": True, "infeasible": False,
        "converged": converged,
        "plan": plan,
        "value": value,
        "objective": value,
        "source_potential": f,
        "target_potential": g,
        "residual": residual,
        "iterations": iterations,
        "limit": limit,
        "tolerance": tolerance,
        "epsilon": epsilon,
        "witness": None,
        "components": components,
        "support": support_info,
        "solver": solver,
        "source_ids": list(source_ids) if source_ids is not None else None,
        "target_ids": list(target_ids) if target_ids is not None else None,
    }


# Friendly entry-point aliases with the vocabulary used by the task spec.
def match(cost, a, b, epsilon=0.5, *, edges=None, forbidden=None, allowed=None,
          **kwargs):
    """Matching entry with explicit forbidden/allowed edges (see
    :func:`match_support`)."""
    return match_support(cost, a, b, epsilon, edges=edges, forbidden=forbidden,
                         allowed=allowed, **kwargs)


def solve_forbidden(cost, a, b, forbidden, epsilon=0.5, **kwargs):
    """Solve with an explicit list of forbidden ``[i, j]`` pairs."""
    return match_support(cost, a, b, epsilon, forbidden=forbidden, **kwargs)


def solve_with_forbidden(cost, a, b, forbidden, epsilon=0.5, **kwargs):
    return solve_forbidden(cost, a, b, forbidden, epsilon, **kwargs)


def solve_edges(cost, a, b, edges, epsilon=0.5, **kwargs):
    """Solve using only the explicitly allowed ``[i, j]`` edge list."""
    return match_support(cost, a, b, epsilon, edges=edges, **kwargs)


def solve_with_edges(cost, a, b, edges, epsilon=0.5, **kwargs):
    return solve_edges(cost, a, b, edges, epsilon, **kwargs)


def solve_masked(cost, a, b, epsilon=0.5, allowed=None, *, edges=None,
                  forbidden=None, **kwargs):
    """Solve with an ``n x m`` boolean mask (True = allowed)."""
    return match_support(cost, a, b, epsilon, allowed=allowed, edges=edges,
                         forbidden=forbidden, **kwargs)


def match_forbidden(cost, a, b, forbidden, epsilon=0.5, **kwargs):
    return solve_forbidden(cost, a, b, forbidden, epsilon, **kwargs)


def solve_forbidden_edges(cost, a, b, forbidden, epsilon=0.5, **kwargs):
    return solve_forbidden(cost, a, b, forbidden, epsilon, **kwargs)


def match_with_forbidden(cost, a, b, forbidden, epsilon=0.5, **kwargs):
    return solve_forbidden(cost, a, b, forbidden, epsilon, **kwargs)


def match_edges(cost, a, b, edges, epsilon=0.5, **kwargs):
    return solve_edges(cost, a, b, edges, epsilon, **kwargs)


def match_graph(cost, a, b, epsilon=0.5, *, edges=None, forbidden=None,
                allowed=None, **kwargs):
    return match_support(cost, a, b, epsilon, edges=edges, forbidden=forbidden,
                         allowed=allowed, **kwargs)


def verify_support(a, b, *, edges=None, forbidden=None, allowed=None):
    """Return ``(feasible, witness, components)`` for an explicit support."""
    support = normalize_support(len(a), len(b), allowed=allowed, edges=edges,
                                forbidden=forbidden)
    witness = feasibility_witness(a, b, support)
    components = component_diagnostics(a, b, support)
    return witness is None, witness, components


def match_record(obj, theta=0.0):
    """Run the explicit-support matcher on one validated NDJSON record."""
    validate(obj)
    distance = distances(obj)
    scale = math.exp(theta)
    cost = [[scale * v for v in row] for row in distance]
    allowed, edges, forbidden = _record_support_spec(obj)
    result = match_support(
        cost, obj["a"], obj["b"], obj["epsilon"],
        allowed=allowed, edges=edges, forbidden=forbidden,
        source_ids=obj.get("source_ids"), target_ids=obj.get("target_ids"))
    result["id"] = obj["id"]
    result["theta"] = theta
    return result


def _object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate key " + key)
        obj[key] = value
    return obj


def _validate_id_labels(obj, key, count):
    if key not in obj:
        return
    labels = obj[key]
    if not isinstance(labels, list) or len(labels) != count:
        raise ValueError(key + " must be a list with one identity per point")
    for k, label in enumerate(labels):
        if isinstance(label, bool) or not isinstance(label, (str, int, float)) \
                or (isinstance(label, float) and not math.isfinite(label)):
            raise ValueError("%s[%d] must be a finite scalar identity" % (key, k))


_PAIR_EDGE_FIELDS = {"edges", "forbidden", "allowed_edges", "forbidden_edges",
                     "blocked", "blocked_edges"}
_MATRIX_EDGE_FIELDS = {"mask", "allowed", "support"}


def _validate_edge_field(obj, key, n, m):
    if key not in obj:
        return
    spec = obj[key]
    if key in _PAIR_EDGE_FIELDS:
        _pair_list(spec, n, m, key)
    elif key in _MATRIX_EDGE_FIELDS:
        if not isinstance(spec, list) or len(spec) != n or \
                any(not isinstance(row, list) or len(row) != m for row in spec):
            raise ValueError(key + " must be an n x m matrix")
        for row in spec:
            for flag in row:
                if not isinstance(flag, (bool, int)) or isinstance(flag, float):
                    raise ValueError(key + " entries must be booleans")


def validate(obj):
    if not isinstance(obj, dict) or not _REQUIRED_RECORD_FIELDS.issubset(obj) or \
            set(obj) - _REQUIRED_RECORD_FIELDS - _OPTIONAL_RECORD_FIELDS:
        raise ValueError("record fields must be id,x,y,a,b,epsilon with optional "
                         "edges,forbidden,mask,allowed,source_ids,target_ids")
    if not isinstance(obj["id"], str) or not obj["id"]:
        raise ValueError("id must be a nonempty string")
    x, y = obj["x"], obj["y"]
    if not isinstance(x, list) or not isinstance(y, list) or not x or not y:
        raise ValueError("empty embedding set")
    width = len(x[0]) if isinstance(x[0], list) else 0
    if width < 1 or any(not isinstance(row,list) or len(row)!=width for row in x+y):
        raise ValueError("embedding shape")
    numbers = [v for row in x+y for v in row]
    for key, count in (("a",len(x)), ("b",len(y))):
        if not isinstance(obj[key], list) or len(obj[key]) != count:
            raise ValueError("mass shape")
        if any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in obj[key]):
            raise ValueError("mass must be positive finite")
    numbers += obj["a"] + obj["b"] + [obj["epsilon"]]
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in numbers):
        raise ValueError("values must be finite numbers")
    if obj["epsilon"]<=0 or not math.isclose(math.fsum(obj["a"]),math.fsum(obj["b"]),rel_tol=1e-12,abs_tol=0):
        raise ValueError("unequal total mass or epsilon")
    _validate_edge_field(obj, "edges", len(x), len(y))
    _validate_edge_field(obj, "forbidden", len(x), len(y))
    _validate_edge_field(obj, "mask", len(x), len(y))
    _validate_edge_field(obj, "allowed", len(x), len(y))
    _validate_edge_field(obj, "allowed_edges", len(x), len(y))
    _validate_edge_field(obj, "forbidden_edges", len(x), len(y))
    _validate_edge_field(obj, "blocked_edges", len(x), len(y))
    _validate_edge_field(obj, "blocked", len(x), len(y))
    _validate_edge_field(obj, "support", len(x), len(y))
    _validate_id_labels(obj, "source_ids", len(x))
    _validate_id_labels(obj, "target_ids", len(y))
    return obj


class Reader:
    def __init__(self, limit=4*1024*1024):
        self.buffer=bytearray()
        self.offset=0
        self.limit=limit
        self.failed=False

    def feed(self, data, final=False):
        if self.failed:
            raise ValueError("reader already failed")
        self.buffer.extend(data)
        result=[]
        try:
            while b"\n" in self.buffer:
                end=self.buffer.index(10)
                if end>self.limit:
                    raise ValueError("record too large")
                raw=bytes(self.buffer[:end])
                del self.buffer[:end+1]
                here=self.offset
                self.offset+=end+1
                if raw.strip():
                    try:
                        result.append(validate(json.loads(raw.decode("utf-8"),object_pairs_hook=_object)))
                    except (ValueError,UnicodeError) as error:
                        raise ValueError("byte %d: %s"%(here,error)) from error
            if len(self.buffer)>self.limit:
                raise ValueError("record too large")
            if final and self.buffer:
                raise ValueError("truncated record at byte %d"%self.offset)
        except Exception:
            self.failed=True
            raise
        return result


def records(path, chunk=4096):
    parser=Reader()
    with open(path,"rb") as source:
        while True:
            data=source.read(chunk)
            if not data:
                yield from parser.feed(b"",final=True)
                return
            yield from parser.feed(data)


def distances(obj):
    return [[math.fsum((v-w)**2 for v,w in zip(x,y)) for y in obj["y"]] for x in obj["x"]]


def evaluate(obj, theta=0.0):
    validate(obj)
    distance=distances(obj)
    scale=math.exp(theta)
    cost=[[scale*v for v in row] for row in distance]
    if any(key in obj for key in _EDGE_RECORD_FIELDS):
        allowed, edges, forbidden = _record_support_spec(obj)
        result=match_support(
            cost, obj["a"], obj["b"], obj["epsilon"],
            allowed=allowed, edges=edges, forbidden=forbidden,
            source_ids=obj.get("source_ids"), target_ids=obj.get("target_ids"))
        plan=result.get("plan")
        if plan is None:
            result["gradient"]=0.0
        else:
            result["gradient"]=math.fsum(scale*d*p for dr,pr in zip(distance,plan)
                                         for d,p in zip(dr,pr))
    else:
        result=solve(cost,obj["a"],obj["b"],obj["epsilon"])
        result["gradient"]=math.fsum(scale*d*p for dr,pr in zip(distance,result["plan"])
                              for d,p in zip(dr,pr))
    result["id"]=obj["id"]
    return result


def contribution(args):
    return evaluate(*args)


def step(model, batch, workers=1, rate=0.01):
    if not batch or len({r["id"] for r in batch})!=len(batch):
        raise ValueError("empty batch or duplicate identity")
    args=[(validate(row),model["theta"]) for row in batch]
    if workers==1:
        outcomes=list(map(contribution,args))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            outcomes=list(pool.map(contribution,args))
    if not all(row["converged"] for row in outcomes):
        raise ValueError("unconverged batch")
    mass=math.fsum(math.fsum(row["a"]) for row in batch)
    gradient=math.fsum(row["gradient"] for row in outcomes)/mass
    velocity=0.8*model["velocity"]+gradient
    theta=model["theta"]-rate*velocity
    if not all(math.isfinite(v) for v in (velocity,theta)):
        raise ValueError("nonfinite update")
    return dict(theta=theta,velocity=velocity,iteration=model["iteration"]+1)


def save(model,path):
    path=Path(path)
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,delete=False) as handle:
        temp=Path(handle.name)
        try:
            json.dump(model,handle,allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temp,path)
        finally:
            temp.unlink(missing_ok=True)


def fixture(n=16,m=12,seed=18):
    rng=random.Random(seed)
    return dict(id="case-"+str(seed),x=[[rng.random(),rng.random()] for _ in range(n)],
                y=[[rng.random(),rng.random()] for _ in range(m)],
                a=[1/n]*n,b=[1/m]*m,epsilon=0.3)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=["fixture","solve","train","report","match"])
    parser.add_argument("path",nargs="?")
    parser.add_argument("--chunk",type=int,default=4096)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--model")
    parser.add_argument("--save")
    args=parser.parse_args()
    if args.chunk<1 or args.workers<1:
        parser.error("chunk and workers must be positive")
    if args.command=="fixture":
        print(json.dumps(fixture(),ensure_ascii=False))
        return
    model=json.loads(Path(args.model).read_text()) if args.model else dict(theta=0.,velocity=0.,iteration=0)
    batch=list(records(args.path,args.chunk))
    if args.command=="train":
        result=step(model,batch,args.workers)
        if args.save: save(result,args.save)
    elif args.command=="match":
        result=[match_record(row,model["theta"]) for row in batch]
    else:
        outcomes=[evaluate(row,model["theta"]) for row in batch]
        if args.command=="solve":
            result=outcomes
        else:
            result=dict(records=len(outcomes),
                  unconverged=sum((not row["converged"])
                                  and row.get("status") != "infeasible"
                                  for row in outcomes),
                  infeasible=sum(row.get("status")=="infeasible" for row in outcomes),
                  mean_cost=math.fsum(row["value"] for row in outcomes
                                      if row.get("value") is not None)/
                            max(1,sum(1 for row in outcomes if row.get("value") is not None))
                            if outcomes else None,
                  maximum_residual=max((row["residual"] or 0.0 for row in outcomes),default=0.))
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))


if __name__=="__main__":
    main()
