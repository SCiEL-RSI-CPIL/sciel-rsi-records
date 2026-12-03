import argparse
import bisect
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

import curvature
import gen


def turning(X):
    a = X - np.roll(X, 1, axis=0)
    b = np.roll(X, -1, axis=0) - X
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    cosang = np.clip((a * b).sum(1) / (na * nb), -1, 1)
    return np.arccos(cosang), na, nb


def smooth_period_length(body, sg, m=1 << 20):
    u = np.linspace(0.0, 2 * math.pi, m + 1)
    p = np.column_stack(body.point(sg, u))
    return np.linalg.norm(np.diff(p, axis=0), axis=1).sum()


def smooth_min_curvature_radius(body, sg, m=1 << 22):
    u = np.linspace(0.0, 2 * math.pi, m, endpoint=False)
    k = max(float(curvature.kappa(body, sg, u[i:i + (1 << 18)]).max()) for i in range(0, m, 1 << 18))
    return 1 / k


def seg_seg(p1, q1, p2, q2):
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = (d1 * d1).sum(1), (d2 * d2).sum(1), (d2 * r).sum(1)
    b, c = (d1 * d2).sum(1), (d1 * r).sum(1)
    den = a * e - b * b
    ok = den > 1e-30 * a * e
    s = np.where(ok, np.clip((b * f - c * e) / np.where(ok, den, 1.0), 0.0, 1.0), 0.0)
    t = (b * s + f) / e
    tc = np.clip(t, 0.0, 1.0)
    s = np.where(t != tc, np.clip((b * tc - c) / a, 0.0, 1.0), s)
    return np.linalg.norm(p1 + d1 * s[:, None] - p2 - d2 * tc[:, None], axis=1)


def rawdon(X, tau, workers):
    n = len(X)
    E = np.roll(X, -1, axis=0) - X
    el = np.linalg.norm(E, axis=1)
    Ep, elp = np.roll(E, 1, axis=0), np.roll(el, 1)
    ang = np.arccos(np.clip((E * Ep).sum(1) / (el * elp), -1.0, 1.0))
    with np.errstate(divide="ignore"):
        mr = np.minimum(el, elp) / (2 * np.tan(ang / 2))
    s = np.concatenate([[0.0], np.cumsum(el)[:-1]])
    L = el.sum()
    gap = math.pi * tau + 2 * el.max()
    radius = 2.0 + 2 * el.max() + 1e-9
    tree = cKDTree(X)
    best = (np.inf, -1, -1)
    below = 0
    step = 4000
    for i0 in range(0, n, step):
        idx = np.arange(i0, min(n, i0 + step))
        lists = tree.query_ball_point(X[idx], r=radius, workers=workers, return_sorted=False)
        rows = np.repeat(idx, [len(l) for l in lists])
        cols = np.fromiter((j for l in lists for j in l), dtype=np.int64, count=len(rows))
        keep = rows < cols
        rows, cols = rows[keep], cols[keep]
        sep = np.abs(s[rows] - s[cols])
        keep = np.minimum(sep, L - sep) > gap
        rows, cols = rows[keep], cols[keep]
        if not len(rows):
            continue
        d = seg_seg(X[rows], X[(rows + 1) % n], X[cols], X[(cols + 1) % n])
        below += int((d < 2 * tau).sum())
        j = int(np.argmin(d))
        if d[j] < best[0]:
            best = (float(d[j]), int(rows[j]), int(cols[j]))
    return dict(minrad=float(mr.min()), minrad_vertex=int(np.argmin(mr)), edge_edge=best[0], edge_pair=[best[1], best[2]],
                edge_pairs_below_2tau=below, thickness=min(float(mr.min()), best[0] / 2), length=float(L),
                max_edge=float(el.max()), min_edge=float(el.min()))


def diagram(X, cell):
    e1 = np.array([7.0, 1.0, 0.0]) / math.sqrt(50.0)
    g = np.array([-1.0, 7.0, 0.0]) / math.sqrt(50.0)
    P2 = np.column_stack([X @ e1, X[:, 2]])
    depth = X @ g
    n = len(X)
    A, B = P2, np.roll(P2, -1, axis=0)
    lo = np.floor(np.minimum(A, B) / cell).astype(np.int64)
    hi = np.floor(np.maximum(A, B) / cell).astype(np.int64)
    segs, keys = [], []
    for dx in range(0, int((hi - lo)[:, 0].max()) + 1):
        for dy in range(0, int((hi - lo)[:, 1].max()) + 1):
            m = (lo[:, 0] + dx <= hi[:, 0]) & (lo[:, 1] + dy <= hi[:, 1])
            idx = np.nonzero(m)[0]
            segs.append(idx)
            keys.append((lo[idx, 0] + dx) * 10_000_000 + (lo[idx, 1] + dy))
    segs, keys = np.concatenate(segs), np.concatenate(keys)
    order = np.argsort(keys, kind="stable")
    segs, keys = segs[order], keys[order]
    bounds = np.nonzero(np.diff(keys))[0] + 1
    groups = np.split(segs, bounds)
    cand = set()
    for grp in groups:
        if len(grp) > 1:
            for i in range(len(grp)):
                for j in range(i + 1, len(grp)):
                    a, b = int(grp[i]), int(grp[j])
                    if a > b:
                        a, b = b, a
                    if b - a > 1 and not (a == 0 and b == n - 1):
                        cand.add((a, b))
    crossings = []
    for a, b in cand:
        p, r = A[a], B[a] - A[a]
        q, sv = A[b], B[b] - A[b]
        den = r[0] * sv[1] - r[1] * sv[0]
        if den == 0:
            continue
        t = ((q[0] - p[0]) * sv[1] - (q[1] - p[1]) * sv[0]) / den
        u = ((q[0] - p[0]) * r[1] - (q[1] - p[1]) * r[0]) / den
        if 0 <= t < 1 and 0 <= u < 1:
            da = depth[a] + t * (depth[(a + 1) % n] - depth[a])
            db = depth[b] + u * (depth[(b + 1) % n] - depth[b])
            crossings.append((a + t, b + u, da, db))
    return crossings


def determinant(crossings):
    events = []
    for k, (ta, tb, da, db) in enumerate(crossings):
        over_a = da > db
        events.append((ta, k, over_a))
        events.append((tb, k, not over_a))
    events.sort()
    under = [e for e in events if not e[2]]
    C = len(crossings)
    nu = len(under)
    pos = [e[0] for e in under]
    def arc_index(t):
        j = bisect.bisect_right(pos, t) - 1
        return j % nu
    rows, cols, vals = [], [], []
    for k, (ta, tb, da, db) in enumerate(crossings):
        t_over, t_under = (ta, tb) if da > db else (tb, ta)
        j = bisect.bisect_left(pos, t_under)
        incoming = (j - 1) % nu
        outgoing = j % nu
        over = arc_index(t_over)
        for col, v in ((over, 2.0), (incoming, -1.0), (outgoing, -1.0)):
            rows.append(k); cols.append(col); vals.append(v)
    M = csc_matrix((vals, (rows, cols)), shape=(C, nu))
    M = M[1:, 1:].tocsc()
    lu = splu(M)
    diag = lu.U.diagonal()
    logdet = np.sum(np.log(np.abs(diag)))
    return float(np.exp(logdet)), C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("construction")
    ap.add_argument("manifest")
    ap.add_argument("--diagram-ds", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    c = gen.load(a.construction)
    tau = float(c["tau"])
    man = json.load(open(a.manifest))
    path = str(Path(a.manifest).with_name(man["file"]))
    n = man["n"]
    Pn = c["P"] * n
    K = 4 * Pn + 3
    out = dict(knot=f"T(2,{K})", file=man["file"])
    out["sha256"] = hashlib.sha256(open(path, "rb").read()).hexdigest()
    out["sha256_matches_manifest"] = out["sha256"] == man["sha256"]
    X = np.loadtxt(path)
    out["vertices"] = len(X)
    out["max_join_gap_in_generator"] = man["max_join_gap"]
    ang, na, nb = turning(X)
    starts = [p["first_vertex"] for p in man["pieces"]]
    out["max_turning_at_joins_rad"] = float(ang[starts].max())
    out["max_turning_inside_rad"] = float(np.delete(ang, starts).max())
    _, geo = gen.build(c, n, 1.0)
    body = gen.Body(c, np)
    cper = (smooth_period_length(body, 1) + smooth_period_length(body, -1)) / 2
    d = geo["d"]
    caps = (2 * (d[1]["L"] + d[-1]["L"]) + math.pi * (d[1]["D"] + d[-1]["D"])
            + 2 * (d[1]["L"] + d[-1]["L"]) + 4 * geo["Zs"] - 2 * (d[1]["Z"] + d[-1]["Z"]) + 2 * math.pi * geo["D"])
    out["length_smooth"] = 4 * Pn * cper + caps
    out["min_curvature_radius_smooth_body"] = min(smooth_min_curvature_radius(body, 1), smooth_min_curvature_radius(body, -1))
    r = rawdon(X, tau, a.workers)
    out.update({"polygon_" + k: v for k, v in r.items()})
    out["polygon_thickness_at_least_tau"] = r["thickness"] >= tau
    out["polygon_ropelength_per_crossing"] = r["length"] / (r["thickness"] * K)
    out["smooth_ropelength_per_crossing_at_tau"] = out["length_smooth"] / (tau * K)
    pieces_d, _ = gen.build(c, n, a.diagram_ds)
    Xd, _, _ = gen.assemble(pieces_d)
    cr = diagram(Xd, 0.25)
    det, C = determinant(cr)
    out["diagram_vertices"] = len(Xd)
    out["diagram_crossings"] = C
    out["determinant"] = det
    out["seconds"] = time.time() - t0
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
