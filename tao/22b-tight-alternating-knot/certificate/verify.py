"""Interval check (mpmath.iv only) of the phase-modulated four-strand superhelix bound for C22b.

usage: verify.py construction.json [--workers 4] [--controls]

Sections: exact closure data; body scalars, curvature, monotonicity; length; body distance covers; caps; interfaces;
lower-cap covers; interval braid word of one block, for the candidate and for PR 347's parameters; rational tangle
algebra; machine enumeration of all 210 piece pairs; final arithmetic.
Imports nothing of PR 324, PR 347 or of the search. PROOF.md says what the program does not establish.
"""
import json, math, sys, time, multiprocessing as mp_
from fractions import Fraction as Fr
from mpmath import iv, nstr

iv.prec = 110
ZERO = iv.mpf(0)
PI = iv.pi
RESULTS = {}
GIVEN = set()


def I(x):
    x = Fr(x)
    return iv.mpf(x.numerator) / iv.mpf(x.denominator)


def box(lo, hi):
    return iv.mpf([I(lo).a, I(hi).b])


def pos(x):
    return bool(x.a > 0)


def nonzero(x):
    return bool(x.a > 0) or bool(x.b < 0)


def need(name, cond, val=None):
    print(f"  {'PASS' if cond else 'FAIL'} {name}" + (f"  {val}" if val is not None else ""), flush=True)
    RESULTS[name] = bool(cond)


def given(name, why):
    print(f"  BY CONSTRUCTION {name}  ({why})", flush=True)
    RESULTS[name] = True
    GIVEN.add(name)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def leibniz(f, g, k):
    return [sum((math.comb(m, j) * f[j] * g[m - j] for j in range(m + 1)), ZERO) for m in range(k + 1)]


def cos_sin(v, k):
    c, s = iv.cos(v[0]), iv.sin(v[0])
    if k == 0:
        return [c], [s]
    C, S = [c, -s * v[1]], [s, c * v[1]]
    if k >= 2:
        C.append(-c * v[1] ** 2 - s * v[2])
        S.append(-s * v[1] ** 2 + c * v[2])
    if k >= 3:
        C.append(s * v[1] ** 3 - 3 * c * v[1] * v[2] - s * v[3])
        S.append(-c * v[1] ** 3 - 3 * s * v[1] * v[2] + c * v[3])
    return C[:k + 1], S[:k + 1]


class Geo:
    """c=+1 bundle: P(u) = rotation by u/N of (R - r cos v, (h/s) r sin v) plus height (h/N) u - (R/s) r sin v,
    r(u) = sum r_k cos ku, v(u) = u + sum p_k sin ku."""

    def __init__(s, N, R, h, outer, inner, phase):
        s.N, s.R, s.h = N, R, h
        s.sq = iv.sqrt(R * R + h * h)
        s.cth, s.tilt, s.rise = h / s.sq, R / s.sq, h / N
        s.cf = {1: outer, -1: inner}
        s.ph = phase
        s.rmax = {k: s.sup_r(k) for k in s.cf}

    def sup_r(s, sg, n=16384):
        """sup |r| over [0, 2 pi] from interval values on n cells."""
        w = 2 * PI / n
        best = ZERO
        for j in range(n):
            u = iv.mpf([(j * w).a, ((j + 1) * w).b])
            r = s.cf[sg][0] + sum((a * iv.cos(k * u) for k, a in enumerate(s.cf[sg][1:], 1)), ZERO)
            best = iv.mpf(max(best.b, abs(r).b))
        return best

    def rad(s, sg, u, k):
        out = [s.cf[sg][0]] + [ZERO] * k
        for m, a in enumerate(s.cf[sg][1:], 1):
            c, sn = iv.cos(m * u), iv.sin(m * u)
            terms = [c, -sn, -c, sn]
            for d in range(k + 1):
                out[d] = out[d] + a * m ** d * terms[d % 4]
        return [sg * x for x in out]

    def phase(s, u, k):
        out = [u, iv.mpf(1), ZERO, ZERO][:k + 1]
        for m, p in enumerate(s.ph, 1):
            c, sn = iv.cos(m * u), iv.sin(m * u)
            terms = [sn, c, -sn, -c]
            for d in range(k + 1):
                out[d] = out[d] + p * m ** d * terms[d]
        return out

    def pv(s, sg, u, order=1):
        r = s.rad(sg, u, order)
        C, S_ = cos_sin(s.phase(u, order), order)
        rc, S = leibniz(r, C, order), leibniz(r, S_, order)
        A = [s.R - rc[0]] + [-x for x in rc[1:]]
        B = [s.cth * x for x in S]
        t = u / s.N
        ct, st = iv.cos(t), iv.sin(t)
        out = []
        for m in range(order + 1):
            p, q = ZERO, ZERO
            for j in range(m + 1):
                a, b = A[j], B[j]
                for _ in range(m - j):
                    a, b = -b, a
                w = math.comb(m, j) / s.N ** (m - j)
                p, q = p + w * a, q + w * b
            z = s.rise * u - s.tilt * S[0] if m == 0 else (s.rise if m == 1 else ZERO) - s.tilt * S[m]
            out.append((ct * p - st * q, st * p + ct * q, z))
        return out[0] if order == 0 else tuple(out)


def fl(x):
    return [Fr(v) for v in x]


def load(path):
    d = json.load(open(path))
    for x in [d["R"], d["h"], d["tau"]] + d["outer"] + d["inner"] + d["phase"]:
        if type(x) is not str:
            raise SystemExit("parameters must be exact rational strings")
    return parse(d) | dict(tau=Fr(d["tau"]), cap={k: Fr(v) for k, v in d["cap"].items()}, claim=d["claim"],
                           pr=parse(d["control_pr347"]), expected=d["control_pr347"])


def parse(d):
    return dict(P=d["P"], Q=d["Q"], N=Fr(d["P"], d["Q"]), R=Fr(d["R"]), h=Fr(d["h"]), outer=fl(d["outer"]),
                inner=fl(d["inner"]), phase=fl(d["phase"]))


def geo_of(c):
    return Geo(I(c["N"]), I(c["R"]), I(c["h"]), [I(x) for x in c["outer"]], [I(x) for x in c["inner"]],
               [I(x) for x in c["phase"]])


G = THR = TAU = CAP = ARC = BR = None


def init(c, tau):
    global G, THR, TAU
    iv.prec = 110
    G = geo_of(c)
    TAU = I(tau)
    THR = 4 * TAU * TAU


def split(a, b, c_, d, dp):
    if b - a >= d - c_:
        m = (a + b) / 2
        return [(a, m, c_, d, dp + 1), (m, b, c_, d, dp + 1)]
    m = (c_ + d) / 2
    return [(a, b, c_, m, dp + 1), (a, b, m, d, dp + 1)]


def cover_body(job):
    """|P_x(u) - P_y(u+d)|^2 > 4 tau^2 on a rectangle; natural or mean-value leaves."""
    sx, sy, ul, uh, dl, dh = job
    stack = [(ul, uh, dl, dh, 0)]
    leaves, lowest = 0, None
    while stack:
        a, b, c_, d, depth = stack.pop()
        U, D = box(a, b), box(c_, d)
        Px, Vx = G.pv(sx, U)
        Py, Vy = G.pv(sy, U + D)
        df = sub(Px, Py)
        lb = dot(df, df) - THR
        ok = pos(lb)
        if not ok:
            mu, md = (a + b) / 2, (c_ + d) / 2
            mU, mD = I(mu), I(md)
            dm = sub(G.pv(sx, mU, 0), G.pv(sy, mU + mD, 0))
            fm = dot(dm, dm)
            if not (fm - THR).b > 0:
                return leaves, lowest, (float(mu), float(md), str(fm))
            lb = fm + 2 * (dot(df, Vx) - dot(df, Vy)) * (U - mU) - 2 * dot(df, Vy) * (D - mD) - THR
            ok = pos(lb)
        if ok:
            leaves += 1
            v = float(lb.a)
            lowest = v if lowest is None else min(lowest, v)
            continue
        if depth > 44:
            return leaves, lowest, (float(a), float(c_), "depth")
        stack += split(a, b, c_, d, depth)
    return leaves, lowest, None


def rect_jobs(sx, sy, ul, uh, dl, dh, nu, nd):
    du, dd = (uh - ul) / nu, (dh - dl) / nd
    return [(sx, sy, ul + i * du, ul + (i + 1) * du, dl + j * dd, dl + (j + 1) * dd) for i in range(nu) for j in range(nd)]


def bisect_cell(job, test):
    sg, a, b = job
    stack = [(a, b, 0)]
    n = 0
    while stack:
        l, h_, dp = stack.pop()
        if test(sg, box(l, h_)):
            n += 1
            continue
        if dp > 40:
            return n, False
        m = (l + h_) / 2
        stack += [(l, m, dp + 1), (m, h_, dp + 1)]
    return n, True


def curv_test(sg, U):
    _, v, w = G.pv(sg, U, 2)
    vv = dot(v, v)
    x = cross(v, w)
    return pos(vv * vv * vv - TAU * TAU * dot(x, x))


def curvature_cell(job):
    return bisect_cell(job, curv_test)


def climb_test(sg, U):
    return pos(G.pv(sg, U)[1][2])


def monotone_cell(job):
    return bisect_cell(job, climb_test)


def length_cell(job):
    """Midpoint rule on cell j of n of [0, 2 pi] for f = |P'|: int f <= w f(m) + w^3/24 sup f'', f'' from P', P'', P'''."""
    sg, j, n = job
    w = 2 * PI / n
    m = (j + iv.mpf(1) / 2) * w
    v = G.pv(sg, m)[1]
    fm = iv.sqrt(dot(v, v))
    cell = iv.mpf([(j * w).a, ((j + 1) * w).b])
    _, V, W, X = G.pv(sg, cell, 3)
    g, g1, g2 = dot(V, V), 2 * dot(V, W), 2 * (dot(W, W) + dot(V, X))
    if not pos(g):
        raise ValueError("speed")
    f = iv.sqrt(g)
    f2 = g2 / (2 * f) - g1 * g1 / (4 * f * g)
    return upper(w * fm + w ** 3 / 24 * iv.mpf(f2.b))


def upper(x):
    sign, man, exp, _ = x._mpi_[1]
    v = Fr(man) * Fr(2) ** exp
    return -v if sign else v


def length_per_crossing(pool, cells=16384):
    """(1/2) int_0^2pi (|P'_a| + |P'_i|) du: P whole periods per block carry 4P crossings."""
    jobs = [(sg, j, cells) for sg in (1, -1) for j in range(cells)]
    parts = pool.map(length_cell, jobs, chunksize=64)
    tot = I(sum(parts, Fr(0)))
    return tot / 2, cells


def sup_speed(g, sg, n=1440):
    best = None
    w = 2 * PI / n
    for j in range(n):
        u = iv.mpf([(j * w).a, ((j + 1) * w).b])
        v = g.pv(sg, u)[1]
        s_ = iv.sqrt(dot(v, v)).b
        best = s_ if best is None or s_ > best else best
    return iv.mpf(best)


def acos_enclose(co):
    """Rational bracket of acos, verified by strict monotonicity of cos on (0, pi/2)."""
    t0 = Fr(math.acos(float(co.mid)))
    eps = Fr(1, 10 ** 12)
    lo, hi = t0 - eps, t0 + eps
    if not (lo > 0 and pos(iv.cos(I(lo)) - co) and pos(co - iv.cos(I(hi))) and pos(PI / 2 - I(hi))):
        raise ValueError("acos bracket")
    return box(lo, hi)


class Cap:
    def __init__(s, c):
        g = geo_of(c)
        s.d = {}
        for sg, Q in ((1, I(c["cap"]["Q_plus"])), (-1, I(c["cap"]["Q_minus"]))):
            P0, V0 = g.pv(sg, ZERO)
            if not (V0[0].a == 0 and V0[0].b == 0 and P0[1].a == 0 and P0[1].b == 0):
                raise ValueError("end tangent not in the plane X = const")
            n = iv.sqrt(V0[1] ** 2 + V0[2] ** 2)
            p, co = V0[1] / n, V0[2] / n
            if not nonzero(p):
                raise ValueError("the sign of the end tangent component p is not decided by its interval")
            e = 1 if pos(p) else -1
            th = acos_enclose(co)
            X = P0[0]
            s.d[sg] = dict(p=p, co=co, e=e, th=th, X=X, Q=Q, Y=e * Q * (1 - co), Z=Q * abs(p),
                           D=iv.sqrt(X * X + (e * Q * (1 - co)) ** 2), len=Q * th)

    def conn(s, sg, l):
        d = s.d[sg]
        v = l / d["Q"]
        sv, cv = iv.sin(v), iv.cos(v)
        P = (d["X"], d["Q"] * (d["p"] * sv + d["e"] * d["co"] * (cv - 1)), d["Q"] * (d["e"] * d["p"] * (1 - cv) + d["co"] * sv))
        T = (ZERO, d["p"] * cv - d["e"] * d["co"] * sv, d["e"] * d["p"] * sv + d["co"] * cv)
        return P, T


def init_cap(c, tau, arc):
    global CAP, ARC
    init(c, tau)
    CAP = Cap(c)
    ARC = {1: I(arc[0]), -1: I(arc[1])}


def cover_interface(job):
    """Body strand (cb, sb) at phase u in [-8,0] vs connector (cc, sc) at arclength l of the same end."""
    cb, sb, cc, sc, a0, b0, c0, d0 = job
    stack = [(a0, b0, c0, d0, 0)]
    leaves, low = 0, None
    same = cb == cc and sb == sc
    while stack:
        a, b, c_, d, dp = stack.pop()
        U, L = box(a, b), box(c_, d)
        P, V = G.pv(sb, U)
        Cp, T = CAP.conn(sc, L)
        P = (cb * P[0], cb * P[1], P[2])
        V = (cb * V[0], cb * V[1], V[2])
        Cp = (cc * Cp[0], cc * Cp[1], Cp[2])
        T = (cc * T[0], cc * T[1], T[2])
        df = sub(P, Cp)
        lb = dot(df, df) - THR
        ok = pos(lb)
        if not ok and same and pos(PI * TAU - (-I(a)) * ARC[sb] - I(d)):
            leaves += 1
            continue
        if not ok:
            mu, ml = (a + b) / 2, (c_ + d) / 2
            mU, mL = I(mu), I(ml)
            pm = G.pv(sb, mU, 0)
            cm = CAP.conn(sc, mL)[0]
            dm = sub((cb * pm[0], cb * pm[1], pm[2]), (cc * cm[0], cc * cm[1], cm[2]))
            fm = dot(dm, dm)
            if not same and not (fm - THR).b > 0:
                return leaves, low, (float(mu), float(ml), str(fm))
            lb = fm + 2 * dot(df, V) * (U - mU) - 2 * dot(df, T) * (L - mL) - THR
            ok = pos(lb)
        if ok:
            leaves += 1
            low = float(lb.a) if low is None else min(low, float(lb.a))
            continue
        if dp > 44:
            return leaves, low, (float(a), float(c_), "depth")
        stack += split(a, b, c_, d, dp)
    return leaves, low, None


def cover_lowercap(cc):
    """+ connector of side cc vs - semicircle of the unrotated lower template."""
    d_m = CAP.d[-1]
    stack = [(Fr(0), Fr(float(CAP.d[1]["len"].b)) + Fr(1, 10 ** 9), Fr(0), Fr(22, 7), 0)]
    leaves, low = 0, None
    while stack:
        a, b, c_, d, dp = stack.pop()
        L, th = box(a, b), box(c_, d)
        Cp = CAP.conn(1, L)[0]
        Cp = (cc * Cp[0], cc * Cp[1], Cp[2])
        ct, st = iv.cos(th), iv.sin(th)
        df = sub(Cp, (d_m["X"] * ct, d_m["Y"] * ct, d_m["Z"] + d_m["D"] * st))
        f = dot(df, df) - THR
        if pos(f):
            leaves += 1
            low = float(f.a) if low is None else min(low, float(f.a))
            continue
        if dp > 34:
            return leaves, low, (float(a), float(c_))
        stack += split(a, b, c_, d, dp)
    return leaves, low, None


def fr_of(x):
    sign, man, exp, _ = x.mid._mpi_[0]
    v = Fr(man) * (Fr(2) ** exp)
    return -v if sign else v


class Braid:
    """Heights x in [0,1] of one block, F = 7X + Y, depth G = 7Y - X; strands [-Fi, -Fa, Fa, Fi] by the pi rotation."""

    def __init__(s, c):
        s.g = geo_of(c)
        s.P = c["P"]
        s.span = 2 * PI * s.P
        s.height = s.g.rise * s.span
        s.inv, s.memo = {}, {}
        s.fcf = {sg: [float(x.mid) for x in s.g.cf[sg]] for sg in (1, -1)}
        s.fph = [float(x.mid) for x in s.g.ph]

    def float_inverse(s, sg, u0):
        g, cf, ph = s.g, s.fcf[sg], s.fph
        rise, tilt = float(g.rise.mid), float(g.tilt.mid)

        def z(u):
            r = sum(a * math.cos(k * u) for k, a in enumerate(cf))
            v = u + sum(p * math.sin(k * u) for k, p in enumerate(ph, 1))
            return rise * u - tilt * sg * r * math.sin(v)
        t, lo, hi = rise * u0, u0 - 2, u0 + 2
        for _ in range(48):
            m = (lo + hi) / 2
            if z(m) < t:
                lo = m
            else:
                hi = m
        return (lo + hi) / 2

    def inverse(s, j, x):
        key = (j, x)
        if key in s.inv:
            return s.inv[key]
        sg = 1 if j == 0 else -1
        g = s.g
        target = s.height * I(x)
        u = Fr(s.float_inverse(sg, float((s.span * I(x)).mid)))
        for _ in range(9):
            P, V = g.pv(sg, I(u))
            du = fr_of(P[2] - target) / Fr(float(V[2].mid))
            u = Fr(int((u - du) * 2 ** 90), 2 ** 90)
            if abs(du) < Fr(1, 2 ** 80):
                break
        w = Fr(1, 2 ** 72)
        for _ in range(8):
            if bool((g.pv(sg, I(u - w), 0)[2] - target).b < 0) and bool((g.pv(sg, I(u + w), 0)[2] - target).a > 0):
                s.inv[key] = (u - w, u + w)
                return s.inv[key]
            w *= 16
        raise ValueError("inverse bracket")

    def values(s, lo, hi):
        key = (lo, hi)
        if key in s.memo:
            return s.memo[key]
        out = []
        for j, sg in ((0, 1), (1, -1)):
            U = box(s.inverse(j, lo)[0], s.inverse(j, hi)[1])
            P, V = s.g.pv(sg, U)
            dF = (7 * V[0] + V[1]) * s.height / V[2] if pos(V[2]) else iv.mpf(["-inf", "inf"])
            out.append((7 * P[0] + P[1], dF, 7 * P[1] - P[0]))
        s.memo[key] = out
        return out

    def fn(s, kind, lo, hi, idx=0):
        v = s.values(lo, hi)
        a, i = v[0][idx], v[1][idx]
        return {"m": a - i, "p": a + i, "a": a, "i": i}[kind]

    def depth_signs(s, a, b):
        Ga, Gi = s.values(a, b)[0][2], s.values(a, b)[1][2]
        return tuple(bool(x.a > 0) if nonzero(x) else None for x in (Ga, Gi, Ga - Gi, Ga + Gi))

    def cover(s, kind, lo, hi):
        """All zeros of the kind on [lo,hi]: each returned bracket holds exactly one, simple; nothing else has any."""
        s.inv, s.memo = {}, {}
        stack = [(lo, hi, 0)]
        leaves, roots = 0, []
        while stack:
            l, h_, dp = stack.pop()
            if nonzero(s.fn(kind, l, h_)):
                leaves += 1
                continue
            if nonzero(s.fn(kind, l, h_, 1)):
                fl_, fh = s.fn(kind, l, l), s.fn(kind, h_, h_)
                if nonzero(fl_) and nonzero(fh):
                    leaves += 1
                    if bool(fl_.a > 0) == bool(fh.a > 0):
                        continue
                    a, b, sa = l, h_, bool(fl_.a > 0)
                    while b - a > Fr(1, 2 ** 48):
                        m = (a + b) / 2
                        fm = s.fn(kind, m, m)
                        if not nonzero(fm):
                            raise ValueError("refine")
                        if bool(fm.a > 0) == sa:
                            a = m
                        else:
                            b = m
                    roots.append((a, b, kind) + s.depth_signs(a, b))
                    continue
            if dp > 50:
                raise ValueError(f"no decision at {float(l)}")
            m = (l + h_) / 2
            stack += [(l, m, dp + 1), (m, h_, dp + 1)]
        return leaves, roots


def init_braid(c):
    global BR
    iv.prec = 110
    BR = Braid(c)


def braid_chunk(job):
    return BR.cover(*job)


def mm(a, b):
    return [[a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]],
            [a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]]]


def assemble(events, flip=False):
    """Word and colour action from the ordered events; every swap must be of adjacent lanes with a certain depth sign."""
    order, word, M = [0, 1, 2, 3], [], [[1, 0], [0, 1]]
    pairs_of = {"m": [(0, 1), (2, 3)], "p": [(0, 2), (1, 3)], "a": [(1, 2)], "i": [(0, 3)]}
    for ev in events:
        kind, signs = ev[2], ev[3:]
        for j, k in sorted(pairs_of[kind], key=lambda p: min(order.index(p[0]), order.index(p[1]))):
            x, y = order.index(j), order.index(k)
            if abs(x - y) != 1:
                raise ValueError("crossing strands not adjacent")
            ix = min(x, y)
            left, right = order[ix], order[ix + 1]
            gap = depth_sign(left, right, *signs)
            if gap is None:
                raise ValueError("depth sign undecided")
            sign = (1 if gap else -1) * (-1 if flip else 1)
            word.append(sign * (ix + 1))
            M = mm([[1, 0], [sign, 1]] if ix in (0, 2) else [[1, -sign], [0, 1]], M)
            order[ix], order[ix + 1] = right, left
    return word, M, order


def depth_sign(l, r, Ga, Gi, diff, summ):
    """True if depth[l] > depth[r], with depth = [-Gi, -Ga, Ga, Gi]."""
    neg = lambda b: None if b is None else not b
    table = {(1, 2): neg(Ga), (2, 1): Ga, (0, 3): neg(Gi), (3, 0): Gi,
             (2, 3): diff, (3, 2): neg(diff), (0, 1): diff, (1, 0): neg(diff),
             (0, 2): neg(summ), (2, 0): summ, (1, 3): neg(summ), (3, 1): summ}
    return table[(l, r)]


def braid_word(c, name, workers, chunks=1024):
    t0 = time.time()
    pool = mp_.get_context("fork").Pool(workers, initializer=init_braid, initargs=(c,))
    jobs = [(k, Fr(j, chunks), Fr(j + 1, chunks)) for k in "mpai" for j in range(chunks)]
    out = pool.map(braid_chunk, jobs, chunksize=4)
    pool.close()
    leaves = sum(o[0] for o in out)
    events = sorted((r for o in out for r in o[1]), key=lambda e: e[0])
    ok = all(a[1] < b[0] for a, b in zip(events, events[1:]))
    need(f"{name}: event brackets strictly ordered", ok)
    word, M, perm = assemble(events)
    counts = {k: sum(e[2] == k for e in events) for k in "mpai"}
    print(f"  {name}: leaves {leaves} events {len(events)} roots {counts} crossings {len(word)} matrix {M} permutation {perm} {time.time() - t0:.0f}s", flush=True)
    need(f"{name}: material permutation is the identity", perm == [0, 1, 2, 3])
    need(f"{name}: block action is [[1,0],[4P,1]]", M == [[1, 0], [4 * c["P"], 1]], str(M))
    return word, M, counts, events


def determinants(word, P):
    """Fox colourings of the closure with the physical word, after quotienting the constant colouring (y = 0)."""
    out = []
    for n in (1, 2, 3):
        col = [1, 0, -2, -1]
        for _ in range(n):
            for g in word:
                j = abs(g) - 1
                x, y = col[j], col[j + 1]
                col[j], col[j + 1] = (2 * x - y, x) if g > 0 else (y, 2 * y - x)
        out.append(math.gcd(col[2] - col[0], col[3] - 2 * col[0] + col[1]))
    return out


STRANDS = [("A", "a"), ("A", "i"), ("B", "a"), ("B", "i")]
PIECES = ([("body", *s) for s in STRANDS] + [("lconn", *s) for s in STRANDS] + [("lsemi", r) for r in "ai"]
          + [("uconn", *s) for s in STRANDS] + [("uvert", *s) for s in STRANDS] + [("usemi", "S1"), ("usemi", "S2")])
USEMI = {"S1": {("A", "i"), ("B", "a")}, "S2": {("A", "a"), ("B", "i")}}
SIGN = {"A": 1, "B": -1, "a": 1, "i": -1}
CURV = "|v|^6 > tau^2 |v x a|^2 everywhere"
COMMON = ["X+ > tau", "X- - X+ > 2 tau"]
EVEN = "radii even (cosines only) and phase odd (sines only)"


def block(p):
    return {"body": "body", "lconn": "lower", "lsemi": "lower", "uconn": "upper", "uvert": "upper", "usemi": "upper"}[p[0]]


def iface(b, c):
    return f"interface body c={SIGN[b[1]]} r={SIGN[b[2]]} vs connector c={SIGN[c[1]]} r={SIGN[c[2]]}"


def classify(p, q):
    """The named checks that settle a pair of pieces; each name must be a passed check of this run."""
    kinds = {p[0], q[0]}
    if block(p) != block(q) and "body" not in kinds:
        return ["2 pi h > 2 tau (ends apart)"]
    if p == q and p[0] == "body":
        return ["outer short arc 7/5 Va < pi tau", "cover a-a", "9 rise - 2 rmax tilt > 2 tau"] if p[2] == "a" else ["inner short arc 9 Vi < pi tau", "9 rise - 2 rmax tilt > 2 tau"]
    if p == q:
        return ["Q+, Q- radii >= tau", "D+ > 4 tau", "D > 4 tau", "D- > tau"]
    if kinds == {"body"}:
        return ["R - rmax >= tau", "h > R"] if p[1] != q[1] else ["cover a-i", "9 rise - 2 rmax tilt > 2 tau"]
    if "body" in kinds:
        b, o = (p, q) if p[0] == "body" else (q, p)
        if o[0] in ("lconn", "uconn"):
            return [iface(b, o), "8 rise - rmax tilt > 2 tau (body tail)", "connectors shorter than 16", EVEN]
        return ["Z- > 2 tau", "Z' > 0 for both strands"]
    if p[0] == "lsemi" and q[0] == "lsemi":
        return ["Z+ > Z- + D- + 2 tau"]
    if {p[0], q[0]} == {"lconn"} or {p[0], q[0]} == {"uconn"} or {p[0], q[0]} == {"uvert"} or {p[0], q[0]} == {"uconn", "uvert"}:
        if p[1:] != q[1:]:
            return COMMON
        return [CURV, "Q+, Q- radii >= tau"]
    if kinds == {"lconn", "lsemi"}:
        c, s = (p, q) if p[0] == "lconn" else (q, p)
        if c[2] == s[1]:
            return ["D+ > 4 tau", "Y+ sqrt3/2 > 2 tau"] if c[2] == "a" else ["X- > 2 tau", "D- > tau"]
        return [f"lower cap: + connector side {SIGN[c[1]]} vs - semicircle"] if c[2] == "a" else ["Z+ > Z- + D- + 2 tau"]
    if kinds == {"uconn", "usemi"}:
        return ["clearance Zstar - Z+ > 2 tau"]
    if kinds == {"uvert", "usemi"}:
        v, s = (p, q) if p[0] == "uvert" else (q, p)
        return ["D > 4 tau"] if v[1:] in USEMI[s[1]] else ["d_planes > 2 tau"]
    if kinds == {"usemi"}:
        return ["d_planes > 2 tau"]
    raise ValueError(f"unclassified pair {p} {q}")


def exhaustion():
    from itertools import combinations_with_replacement as cwr
    tab = {}
    missing = []
    for p, q in cwr(PIECES, 2):
        key = "/".join(sorted({block(p), block(q)}))
        tab[key] = tab.get(key, 0) + 1
        for name in classify(p, q):
            if not RESULTS.get(name):
                missing.append((p, q, name))
    print("  pair blocks", tab)
    need("all 210 unordered piece pairs mapped to passed checks", tab == {"body": 10, "body/lower": 24, "body/upper": 40, "lower": 21, "lower/upper": 60, "upper": 55} and not missing, str(missing[:3]) if missing else None)
    return tab


def tangle_algebra(P):
    U, Ui, V, Vi = [[1, 0], [1, 1]], [[1, 0], [-1, 1]], [[1, -1], [0, 1]], [[1, 1], [0, 1]]
    Id = [[1, 0], [0, 1]]
    J = [[0, 0], [4 * P, 0]]
    U3 = mm(U, mm(Id, mm(U, U)))
    UJU2 = mm(U, mm(J, mm(U, U)))
    ok = mm(U, Ui) == Id and mm(V, Vi) == Id and mm(U, mm(V, U)) == mm(V, mm(U, V)) and mm(J, J) == [[0, 0], [0, 0]]
    need("sigma actions: inverses and braid relation", ok)
    need("U (I + nJ) U^2 = [[1,0],[4Pn+3,1]] for every n", U3 == [[1, 0], [3, 1]] and UJU2 == [[0, 0], [4 * P, 0]])
    low, up = {0: 3, 3: 0, 1: 2, 2: 1}, {0: 2, 2: 0, 1: 3, 3: 1}
    if not (low[0] == 3 and up[3] == 1 and low[1] == 2 and up[2] == 0):
        raise ValueError("cap matchings")
    given("caps close to one component (matchings 03,12 and 02,13)", "the cap matchings are fixed by the construction of PR 324")
    need("4Pn+3 odd", (4 * P + 3) % 2 == 1)


def geometry(c, workers, covers=True):
    t0 = time.time()
    tau = c["tau"]
    g = geo_of(c)
    TAU_ = I(tau)
    print("candidate N", c["N"], "tau", float(tau), flush=True)
    print("== exact closure data")
    need("gcd(P,Q) = 1 and N = P/Q", math.gcd(c["P"], c["Q"]) == 1 and c["N"] == Fr(c["P"], c["Q"]))
    need("crossings slope 4P", c["claim"]["crossings_slope"] == 4 * c["P"], f"4P = {4 * c['P']}")
    if not (len(c["outer"]) <= 11 and len(c["inner"]) <= 11 and len(c["phase"]) <= 10):
        raise ValueError("at most 11 radius and 10 phase coefficients")
    given(EVEN, "radii are cosine series and the phase a sine series by the parametrisation")
    need("44/7 > 2 pi", pos(I(Fr(44, 7)) - 2 * PI))
    print("== body scalars")
    need("h > R", pos(g.h - g.R))
    need("R - rmax >= tau", pos(g.R - g.rmax[1] - TAU_) and pos(g.R - g.rmax[-1] - TAU_), str((g.R - g.rmax[1]).a))
    need("9 rise - 2 rmax tilt > 2 tau", pos(g.rise * 9 - 2 * g.rmax[1] * g.tilt - 2 * TAU_) and pos(g.rise * 9 - 2 * g.rmax[-1] * g.tilt - 2 * TAU_) and pos(g.rmax[1] - g.rmax[-1]))
    need("both radii positive (r0 > sum |r_k|)", pos(c_min(g, 1)) and pos(c_min(g, -1)))
    Va, Vi = sup_speed(g, 1), sup_speed(g, -1)
    print("  sup speed", Va.b, Vi.b)
    need("outer short arc 7/5 Va < pi tau", pos(PI * TAU_ - I(Fr(7, 5)) * Va))
    need("inner short arc 9 Vi < pi tau", pos(PI * TAU_ - 9 * Vi))
    pool = mp_.get_context("fork").Pool(workers, initializer=init, initargs=(c, tau))
    print("== curvature, monotone", flush=True)
    jobs = [(sg, Fr(j) * Fr(44, 7) / 1024, Fr(j + 1) * Fr(44, 7) / 1024) for sg in (1, -1) for j in range(1024)]
    r = pool.map(curvature_cell, jobs, chunksize=8)
    need(CURV, all(x[1] for x in r), f"leaves {sum(x[0] for x in r)}")
    r = pool.map(monotone_cell, jobs, chunksize=8)
    need("Z' > 0 for both strands", all(x[1] for x in r), f"leaves {sum(x[0] for x in r)}")
    print("== length", flush=True)
    L, cells = length_per_crossing(pool)
    print(f"  length per crossing <= {L.b}  ({cells} midpoint cells per strand on [0, 2 pi] with second-derivative remainder)", flush=True)
    if covers:
        print("== body distance > 2 tau", flush=True)
        for name, jb in (("a-i", rect_jobs(1, -1, Fr(0), Fr(44, 7), Fr(-9), Fr(9), 64, 128)), ("a-a", rect_jobs(1, 1, Fr(0), Fr(44, 7), Fr(7, 5), Fr(9), 64, 64))):
            t1 = time.time()
            out = pool.map(cover_body, jb, chunksize=4)
            fails = [o[2] for o in out if o[2]]
            low = min((o[1] for o in out if o[1] is not None), default=None)
            need(f"cover {name}", not fails, f"leaves {sum(o[0] for o in out)} min lb {low} {time.time() - t1:.0f}s {fails[:3]}")
    pool.close()
    return L, Va, Vi, t0


def c_min(g, sg):
    cf = g.cf[sg]
    return cf[0] - sum((abs(x) for x in cf[1:]), ZERO)


def lower_clasp(dp, Zm):
    """A rational angle v_lo on the + connector with height below Z- and Y above |Y-|: Y and Z increase along it."""
    Q, p, co = dp["Q"], dp["p"], dp["co"]
    v = Fr(0)
    step = Fr(1, 1024)
    while True:
        z = Q * (p * (1 - iv.cos(I(v + step))) + co * iv.sin(I(v + step)))
        if not (z.b < Zm.a):
            break
        v += step
    y = Q * (p * iv.sin(I(v)) + co * (iv.cos(I(v)) - 1))
    zv = Q * (p * (1 - iv.cos(I(v))) + co * iv.sin(I(v)))
    return v if pos(Zm - zv) and pos(y - abs(CAPY[0])) and pos(I(v) - 0) and pos(dp["th"] - I(v)) else None


CAPY = [ZERO]


def caps(c, Va, Vi, workers):
    tau = c["tau"]
    g = geo_of(c)
    TAU_ = I(tau)
    print("== caps", flush=True)
    clear = c["cap"]["clearance"]
    cap = Cap(c)
    given("end tangents lie in the planes X = const (reversal symmetry at u = 0)", "Cap() raises unless x'(0) and y(0) are exactly 0")
    dp, dm = cap.d[1], cap.d[-1]
    CAPY[0] = dm["Y"]
    Xp, Xm = dp["X"], dm["X"]
    T2 = 2 * TAU_
    need("0<c_r<1, p_a>0", pos(dp["co"]) and pos(dm["co"]) and pos(1 - dp["co"]) and pos(1 - dm["co"]) and pos(dp["p"]), f"c_a {float(dp['co'].a):.3e} c_i {float(dm['co'].a):.6f} p_-i {float(dm['p'].mid):.6f} e_-i {dm['e']}")
    need("end tangent signs decided by intervals: e p > 0 for both strands", pos(dp["e"] * dp["p"]) and pos(dm["e"] * dm["p"]), f"e_a {dp['e']} e_-i {dm['e']} p_-i in [{float(dm['p'].a):.9f}, {float(dm['p'].b):.9f}]")
    need("X+ > tau", pos(Xp - TAU_), str(Xp.a))
    need("X- > 2 tau", pos(Xm - T2))
    need("X- - X+ > 2 tau", pos(Xm - Xp - T2))
    Yp, y = dp["Y"], -dm["Y"]
    Zstar = dp["Z"] + I(clear)
    Dd = iv.sqrt((Xm + Xp) ** 2 + (Yp - y) ** 2) / 2
    need("D+ > 4 tau", pos(dp["D"] - 4 * TAU_))
    need("D > 4 tau", pos(Dd - 4 * TAU_), str(Dd.a))
    need("D- > tau", pos(dm["D"] - TAU_))
    need("Z- > 2 tau", pos(dm["Z"] - T2))
    need("Z+ > Z- + D- + 2 tau", pos(dp["Z"] - dm["Z"] - dm["D"] - T2))
    need("Y+ sqrt3/2 > 2 tau", pos(Yp * iv.sqrt(3) / 2 - T2))
    need("Y+ > |y| (upper crossing depths)", pos(Yp - y) and pos(Yp + y), f"y = {float(y.mid):.6f}")
    v_lo = lower_clasp(dp, dm["Z"])
    need("lower clasp depths: + connector Y at heights >= Z- exceeds |Y-|", v_lo is not None, None if v_lo is None else f"v_lo = {float(v_lo)}")
    need("d_planes > 2 tau", pos((Xm * Yp + Xp * y) / Dd - T2))
    need("clearance Zstar - Z+ > 2 tau", pos(I(clear) - T2))
    need("Q+, Q- radii >= tau", pos(dp["Q"] - TAU_) and pos(dm["Q"] - TAU_))
    need("8 rise - rmax tilt > 2 tau (body tail)", pos(8 * g.rise - g.rmax[1] * g.tilt - T2))
    need("connectors shorter than 16", pos(16 - dp["len"]) and pos(16 - dm["len"]), f"{float(dp['len'].b):.4f} {float(dm['len'].b):.4f}")
    need("2 pi h > 2 tau (ends apart)", pos(2 * PI * g.h - T2))
    El = 2 * (dp["len"] + dm["len"]) + PI * (dp["D"] + dm["D"])
    Eu = 2 * (dp["len"] + dm["len"]) + 4 * Zstar - 2 * (dp["Z"] + dm["Z"]) + 2 * PI * Dd
    E = El + Eu
    need("cap lengths E_lower + E_upper < 150", pos(150 - E), f"E in [{nstr(E.a, 15)}, {nstr(E.b, 15)}]")
    print("== interfaces (16) and lower-cap covers (2)", flush=True)
    arc = (Fr(float(Va.b)) + Fr(1, 10 ** 9), Fr(float(Vi.b)) + Fr(1, 10 ** 9))
    pool = mp_.get_context("fork").Pool(workers, initializer=init_cap, initargs=(c, tau, arc))
    jobs, tags = [], []
    for cb in (1, -1):
        for sb in (1, -1):
            for cc in (1, -1):
                for sc in (1, -1):
                    lm = Fr(float(cap.d[sc]["len"].b)) + Fr(1, 10 ** 9)
                    jb = [(cb, sb, cc, sc, Fr(-8) + Fr(j, 3), Fr(-8) + Fr(j + 1, 3), Fr(0), lm) for j in range(24)]
                    jobs += jb
                    tags += [(cb, sb, cc, sc)] * len(jb)
    per = {}
    for t, o in zip(tags, pool.map(cover_interface, jobs, chunksize=2)):
        e = per.setdefault(t, [0, []])
        e[0] += o[0]
        if o[2]:
            e[1].append(o[2])
    for t, e in sorted(per.items()):
        need(f"interface body c={t[0]} r={t[1]} vs connector c={t[2]} r={t[3]}", not e[1], f"leaves {e[0]} {e[1][:2]}")
    for cc, o in zip((1, -1), pool.map(cover_lowercap, [1, -1])):
        need(f"lower cap: + connector side {cc} vs - semicircle", not o[2], f"leaves {o[0]}")
    pool.close()
    return E


def main():
    c = load(sys.argv[1])
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4
    if "--controls" in sys.argv:
        return controls(c, workers)
    L, Va, Vi, t0 = geometry(c, workers)
    E = caps(c, Va, Vi, workers)
    print("== braid word, control PR 347 parameters", flush=True)
    _, _, counts, ev_pr = braid_word(c["pr"], "PR 347", workers)
    word_pr, _, _ = assemble(ev_pr)
    need("PR 347: events and crossings as published", len(ev_pr) == c["expected"]["expected_events"] and len(word_pr) == c["expected"]["expected_crossings"], f"events {len(ev_pr)} crossings {len(word_pr)}")
    print("== braid word, candidate", flush=True)
    word, M, _, events = braid_word(c, "candidate", workers)
    need(f"block action of the candidate is [[1,0],[{4 * c['P']},1]]", M == [[1, 0], [4 * c["P"], 1]])
    need("mirrored depths give the inverse action (the sign is read from the geometry)", assemble(events, flip=True)[1] == [[1, 0], [-4 * c["P"], 1]])
    dets = determinants(word, c["P"])
    need("closure determinants 4Pn+3 for n = 1, 2, 3 from the physical word", dets == [4 * c["P"] * n + 3 for n in (1, 2, 3)], str(dets))
    print("== rational tangle algebra", flush=True)
    tangle_algebra(c["P"])
    print("== piece pairs", flush=True)
    exhaustion()
    print("== bound", flush=True)
    TAU_ = I(c["tau"])
    B = L / TAU_
    claim = Fr(c["claim"]["bound"])
    need("c / tau < claimed bound", pos(I(claim) - B), f"c/tau <= {B.b}  claim {float(claim)}")
    need("below PR 347's 7.087559024", pos(I(Fr(7087559024, 10 ** 9)) - B))
    for n, value in sorted(c["claim"]["finite"].items()):
        K = 4 * c["P"] * int(n) + 3
        Bn = (L * (4 * c["P"] * int(n)) + E) / (TAU_ * K)
        need(f"finite n = {n}, T(2,{K}): (c 4Pn + E) / (tau (4Pn+3)) < {value}", pos(I(Fr(value)) - Bn), f"<= {nstr(Bn.b, 15)}")
    fails = [k for k, v in RESULTS.items() if not v]
    print("elapsed", round(time.time() - t0), "checks", len(RESULTS) - len(GIVEN), "by construction", len(GIVEN), "failed", fails)
    print("RESULT", "PASS_CANDIDATE_UNREFEREED" if not fails else "FAIL", "C22b <=", float(claim))
    sys.exit(1 if fails else 0)


def controls(c, workers):
    """Each corruption must be rejected by the check named beside it."""
    results = []

    def run(name, ok):
        results.append(ok)
        print(f"  {'REJECTED as expected' if ok else 'NOT REJECTED'}: {name}", flush=True)

    c1 = dict(c, tau=Fr(999995, 1000000))
    RESULTS.clear()
    geometry(c1, workers, covers=False)
    run("tau = 999995/1000000, 4.6e-8 above the least curvature radius: the curvature check fails", not RESULTS[CURV])
    RESULTS.clear()
    pool = mp_.get_context("fork").Pool(workers, initializer=init, initargs=(c, c["tau"]))
    L, _ = length_per_crossing(pool)
    pool.close()
    B = L / I(c["tau"])
    low = Fr(c["claim"]["bound"]) - Fr(1, 10 ** 4)
    run(f"claim {float(low)}: bound comparison fails", not pos(I(low) - B))
    RESULTS.clear()
    _, M, _, _ = braid_word(c["pr"], "PR 347 body checked against the candidate's action", workers)
    run(f"another valid braid body (PR 347, N = 331/6): its action is not the candidate's [[1,0],[{4 * c['P']},1]]", M != [[1, 0], [4 * c["P"], 1]] and M == [[1, 0], [4 * c["pr"]["P"], 1]])
    from itertools import combinations_with_replacement as cwr
    names = {name for p, q in cwr(PIECES, 2) for name in classify(p, q)}
    if "cover a-a" not in names:
        raise ValueError("cover a-a is not referenced by classify")
    RESULTS.clear()
    RESULTS.update({name: True for name in names})
    RESULTS["cover a-a"] = False
    exhaustion()
    run("every pair check passed except cover a-a: exhaustion fails", not RESULTS["all 210 unordered piece pairs mapped to passed checks"])
    c4 = dict(c, h=c["h"] * Fr(99, 100))
    RESULTS.clear()
    try:
        Cap(c4)
        run("height 1% lower: the outer end tangent turns downwards and the cap data fail", False)
    except ValueError as e:
        run(f"height 1% lower: cap construction rejects ({e})", True)
    print("CONTROLS", "PASS" if all(results) else "FAIL", len(results))
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
