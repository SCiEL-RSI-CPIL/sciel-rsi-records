"""Refinement check: the ratio L / C^(3/4) of the polygon and of resamplings of the periodic cubic spline through its
vertices. Usage: python3 refine.py CROSSINGS file.txt"""
import sys
import numpy as np
from scipy.interpolate import splprep, splev
from scipy.spatial import cKDTree
sys.path.insert(0, ".")
import verify as V
C = int(sys.argv.pop(1))


def dcsd_pruned(p, cutoff, tol=1e-10):
    n = len(p)
    e = np.roll(p, -1, 0) - p
    l = np.linalg.norm(e, axis=1)
    t = e / l[:, None]
    mid = p + 0.5 * e
    tree = cKDTree(mid)
    best = np.inf
    lmax = l.max()
    for i in range(n):
        j = np.asarray(tree.query_ball_point(mid[i], cutoff + 0.5 * (l[i] + lmax)), dtype=np.intp)
        j = j[(j > i + 1)]
        if i == 0:
            j = j[j != n - 1]
        if len(j) == 0:
            continue
        sub = p.copy()
        best = min(best, segment_block(p, e, l, t, i, j, tol))
    return best


def segment_block(p, e, l, t, i, j, tol):
    n = len(p)
    u, v = e[i], e[j]
    w = p[i] - p[j]
    a = u @ u
    b = v @ u
    c = np.einsum("ij,ij->i", v, v)
    d = w @ u
    f = np.einsum("ij,ij->i", v, w)
    den = a * c - b * b
    with np.errstate(divide="ignore", invalid="ignore"):
        s0 = np.where(den > 0, (b * f - c * d) / den, -1.0)
        t0 = np.where(den > 0, (a * f - b * d) / den, -1.0)
    z, o = np.zeros(len(j)), np.ones(len(j))
    ss = [s0, z, o, np.clip(-d / a, 0, 1), np.clip((b - d) / a, 0, 1), z, z, o, o]
    ts = [t0, np.clip(f / c, 0, 1), np.clip((f + b) / c, 0, 1), z, o, z, o, z, o]
    best = np.inf
    for s, tt in zip(ss, ts):
        inside = (s >= 0) & (s <= 1) & (tt >= 0) & (tt <= 1)
        ch = w + s[:, None] * u - tt[:, None] * v
        dist = np.linalg.norm(ch, axis=1)
        eps = tol * dist
        pu = ch @ t[i]; pprev = ch @ t[(i - 1) % n]; pnext = ch @ t[(i + 1) % n]
        okp = np.where(s <= 0, (pu >= -eps) & (pprev <= eps), np.where(s >= 1, (pu <= eps) & (pnext >= -eps), np.abs(pu) <= eps * 10 + 1e-12 * dist))
        qv = np.einsum("ij,ij->i", ch, t[j]); qprev = np.einsum("ij,ij->i", ch, t[(j - 1) % n]); qnext = np.einsum("ij,ij->i", ch, t[(j + 1) % n])
        okq = np.where(tt <= 0, (qv <= eps) & (qprev >= -eps), np.where(tt >= 1, (qv >= -eps) & (qnext <= eps), np.abs(qv) <= eps * 10 + 1e-12 * dist))
        g = inside & okp & okq
        if g.any():
            best = min(best, float(dist[g].min()))
    return best


def measure(p):
    r = V.minrad(p)
    d = dcsd_pruned(p, 2 * r)
    tau = min(r, d / 2)
    L = float(np.linalg.norm(np.roll(p, -1, 0) - p, axis=1).sum())
    return tau, r, d, L, L / tau / C ** 0.75


def spline(p, k):
    q = np.vstack([p, p[:1]])
    sp, _ = splprep(q.T, s=0, per=1)
    return np.array(splev(np.linspace(0, 1, k * len(p), endpoint=False), sp)).T


def arc(p, h):
    q = np.vstack([p, p[:1]])
    sp, _ = splprep(q.T, s=0, per=1)
    dense = np.array(splev(np.linspace(0, 1, 64 * len(p), endpoint=False), sp)).T
    seg = np.linalg.norm(np.roll(dense, -1, 0) - dense, axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    total = s[-1]
    m = int(round(total / h))
    target = np.linspace(0, total, m, endpoint=False)
    dd = np.vstack([dense, dense[:1]])
    return np.array([np.interp(target, s, dd[:, x]) for x in range(3)]).T


for name in sys.argv[1:]:
    p = V.load(name)
    scale = V.thickness(p)[0] if len(p) < 6000 else 1.0
    print("==", name, "thickness scale", scale)
    print("polygon", [round(x, 9) for x in measure(p)])
    for k in (4, 8, 16):
        print("spline x%d" % k, [round(x, 9) for x in measure(spline(p, k))])
    for h in (0.05, 0.02):
        q = arc(p, h * scale)
        print("arc %.2f tau (n=%d)" % (h, len(q)), [round(x, 9) for x in measure(q)])
