import hashlib
import sys

import numpy as np

PRIME = 2147483629


def load(path):
    return np.loadtxt(path, dtype=np.float64)


def minrad(p):
    e = np.roll(p, -1, 0) - p
    l = np.linalg.norm(e, axis=1)
    t = e / l[:, None]
    tp = np.roll(t, 1, 0)
    th = np.arctan2(np.linalg.norm(np.cross(tp, t), axis=1), np.einsum("ij,ij->i", tp, t))
    m = np.minimum(l, np.roll(l, 1))
    with np.errstate(divide="ignore"):
        r = np.where(th > 0, m / (2 * np.tan(th / 2)), np.inf)
    return float(r.min())


def dcsd(p, cutoff, tol=1e-10):
    n = len(p)
    e = np.roll(p, -1, 0) - p
    l = np.linalg.norm(e, axis=1)
    t = e / l[:, None]
    mid = p + 0.5 * e
    best = np.inf
    for i in range(n):
        j = np.arange(i + 2, n)
        if i == 0:
            j = j[j != n - 1]
        if len(j) == 0:
            continue
        sep = np.linalg.norm(mid[j] - mid[i], axis=1)
        j = j[sep <= cutoff + 0.5 * (l[i] + l[j])]
        if len(j) == 0:
            continue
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
        ss = [s0, np.zeros(len(j)), np.ones(len(j)), np.clip(-d / a, 0, 1), np.clip((b - d) / a, 0, 1),
              np.zeros(len(j)), np.zeros(len(j)), np.ones(len(j)), np.ones(len(j))]
        ts = [t0, np.clip(f / c, 0, 1), np.clip((f + b) / c, 0, 1), np.zeros(len(j)), np.ones(len(j)),
              np.zeros(len(j)), np.ones(len(j)), np.zeros(len(j)), np.ones(len(j))]
        for k, (s, tt) in enumerate(zip(ss, ts)):
            inside = (s >= 0) & (s <= 1) & (tt >= 0) & (tt <= 1)
            ch = w + s[:, None] * u - tt[:, None] * v
            dist = np.linalg.norm(ch, axis=1)
            eps = tol * dist
            pu = ch @ t[i]
            pprev = ch @ t[(i - 1) % n]
            pnext = ch @ t[(i + 1) % n]
            okp = np.where(s <= 0, (pu >= -eps) & (pprev <= eps),
                           np.where(s >= 1, (pu <= eps) & (pnext >= -eps), np.abs(pu) <= eps * 10 + 1e-12 * dist))
            qv = np.einsum("ij,ij->i", ch, t[j])
            qprev = np.einsum("ij,ij->i", ch, t[(j - 1) % n])
            qnext = np.einsum("ij,ij->i", ch, t[(j + 1) % n])
            okq = np.where(tt <= 0, (qv <= eps) & (qprev >= -eps),
                           np.where(tt >= 1, (qv >= -eps) & (qnext <= eps), np.abs(qv) <= eps * 10 + 1e-12 * dist))
            good = inside & okp & okq
            if good.any():
                best = min(best, float(dist[good].min()))
    return best


def thickness(p):
    r = minrad(p)
    d = dcsd(p, 2 * r)
    return min(r, d / 2), r, d


def crossings(p, seed):
    rot, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = (p - p.mean(0)) @ rot
    e = np.roll(q, -1, 0) - q
    n = len(q)
    out = []
    for i in range(n - 2):
        j = np.arange(i + 2, n)
        if i == 0:
            j = j[j != n - 1]
        u = e[i, :2]
        v = e[j, :2]
        r = q[j, :2] - q[i, :2]
        den = u[0] * v[:, 1] - u[1] * v[:, 0]
        k = np.abs(den) > 0
        j, v, r, den = j[k], v[k], r[k], den[k]
        a = (r[:, 0] * v[:, 1] - r[:, 1] * v[:, 0]) / den
        b = (r[:, 0] * u[1] - r[:, 1] * u[0]) / den
        k = (a > 1e-9) & (a < 1 - 1e-9) & (b > 1e-9) & (b < 1 - 1e-9)
        for jj, aa, bb, dd in zip(j[k], a[k], b[k], den[k]):
            zi = q[i, 2] + aa * e[i, 2]
            zj = q[jj, 2] + bb * e[jj, 2]
            if zi > zj:
                out.append((i + aa, jj + bb, 1 if dd > 0 else -1))
            else:
                out.append((jj + bb, i + aa, -1 if dd > 0 else 1))
    return out


def det_mod(m):
    m = m % PRIME
    n = len(m)
    det = 1
    for c in range(n):
        piv = next((r for r in range(c, n) if m[r, c]), None)
        if piv is None:
            return 0
        if piv != c:
            m[[c, piv]] = m[[piv, c]]
            det = -det
        det = det * int(m[c, c]) % PRIME
        inv = pow(int(m[c, c]), PRIME - 2, PRIME)
        rows = np.arange(c + 1, n)
        rows = rows[m[rows, c] != 0]
        if len(rows):
            factor = (m[rows, c] * inv) % PRIME
            m[rows, c:] = (m[rows, c:] - (factor[:, None] * m[c, c:][None, :]) % PRIME) % PRIME
    return det % PRIME


def alexander_mod(cr, t):
    cr = sorted(cr, key=lambda x: x[1])
    under = np.array([x[1] for x in cr])
    n = len(cr)
    m = np.zeros((n, n), dtype=np.int64)
    for row, (over_pos, _, sign) in enumerate(cr):
        over = int(np.searchsorted(under, over_pos)) % n
        inc, out = row, (row + 1) % n
        m[row, over] += 1 - t
        if sign > 0:
            m[row, inc] += t
            m[row, out] -= 1
        else:
            m[row, inc] -= 1
            m[row, out] += t
    return det_mod(m[:-1, :-1] % PRIME)


def torus_mod(p, q, t):
    num = (pow(t, p * q, PRIME) - 1) * (t - 1) % PRIME
    den = (pow(t, p, PRIME) - 1) * (pow(t, q, PRIME) - 1) % PRIME
    return num * pow(den, PRIME - 2, PRIME) % PRIME


def unit(r, t, span):
    for k in range(-span, span + 1):
        tk = pow(t, k % (PRIME - 1), PRIME)
        if r == tk or r == (PRIME - tk) % PRIME:
            return True
    return False


def is_torus(cr, p, q, points=(7, 1234567, 98765431)):
    span = len(cr) + p * q
    for t in points:
        a = alexander_mod(cr, t)
        b = torus_mod(p, q, t)
        if a == 0 or not unit(a * pow(b, PRIME - 2, PRIME) % PRIME, t, span):
            return False
    return True


def main(path, p, q):
    v = load(path)
    c = min(p * (q - 1), q * (p - 1))
    length = float(np.linalg.norm(np.roll(v, -1, 0) - v, axis=1).sum())
    tau, r, d = thickness(v)
    print("file", path, "sha256", hashlib.sha256(open(path, "rb").read()).hexdigest())
    print("vertices", len(v))
    print("polygon length", repr(length))
    print("minRad", repr(r))
    print("dcsd", repr(d))
    print("Rawdon thickness (radius)", repr(tau))
    print("ropelength", repr(length / tau))
    print("crossing number of T(%d,%d)" % (p, q), c)
    print("ropelength / c^(3/4)", repr(length / tau / c ** 0.75))
    cr = crossings(v, 11)
    print("projection crossings", len(cr))
    print("Alexander matches T(%d,%d)" % (p, q), is_torus(cr, p, q))
    others = [(p, q + 2), (p, q - 2), (p + 1, q), (p - 1, q), (p + 1, q + 2), (31, 20), (24, 19)]
    for a, b in others:
        if (a, b) != (p, q) and min(a, b) > 1 and np.gcd(a, b) == 1:
            print("Alexander matches T(%d,%d)" % (a, b), is_torus(cr, a, b))
    cr2 = crossings(v, 29)
    print("second projection crossings", len(cr2), "matches", is_torus(cr2, p, q))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
