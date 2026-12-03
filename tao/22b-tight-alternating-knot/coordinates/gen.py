import argparse
import gzip
import hashlib
import json
import math
from fractions import Fraction as Fr
from pathlib import Path

import mpmath as mp
import numpy as np

mp.mp.dps = 50


def load(path):
    c = json.load(open(path))
    fr = lambda x: Fr(x)
    return dict(P=int(c["P"]), Q=int(c["Q"]), R=fr(c["R"]), h=fr(c["h"]),
                outer=[fr(x) for x in c["outer"]], inner=[fr(x) for x in c["inner"]],
                phase=[fr(x) for x in c["phase"]], tau=fr(c["tau"]),
                Qp=fr(c["cap"]["Q_plus"]), Qm=fr(c["cap"]["Q_minus"]), clear=fr(c["cap"]["clearance"]))


class Body:
    def __init__(s, c, lib):
        s.lib = lib
        m = lib
        s.N = m.mpf(c["P"]) / c["Q"] if lib is mp else c["P"] / c["Q"]
        conv = (lambda x: mp.mpf(x.numerator) / x.denominator) if lib is mp else float
        s.R, s.h = conv(c["R"]), conv(c["h"])
        s.sq = m.sqrt(s.R ** 2 + s.h ** 2)
        s.cf = {1: [conv(x) for x in c["outer"]], -1: [conv(x) for x in c["inner"]]}
        s.ph = [conv(x) for x in c["phase"]]

    def point(s, sg, u):
        m = s.lib
        r = sum(a * m.cos(k * u) for k, a in enumerate(s.cf[sg])) * sg
        v = u + sum(p * m.sin(k * u) for k, p in enumerate(s.ph, 1))
        A = s.R - r * m.cos(v)
        B = (s.h / s.sq) * r * m.sin(v)
        t = u / s.N
        x = m.cos(t) * A - m.sin(t) * B
        y = m.sin(t) * A + m.cos(t) * B
        z = (s.h / s.N) * u - (s.R / s.sq) * r * m.sin(v)
        return x, y, z


def strand(body, c, sg, u):
    x, y, z = body.point(sg, u)
    return (c * x, c * y, z)


def unit(v):
    n = mp.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def tangent(f, t, sign=1):
    d = [mp.diff(lambda w, i=i: f(w)[i], t) for i in range(3)]
    return unit([sign * x for x in d])


def caps_constants(c):
    body = Body(c, mp)
    out = {}
    for sg, Q in ((1, c["Qp"]), (-1, c["Qm"])):
        P0 = body.point(sg, mp.mpf(0))
        T0 = tangent(lambda w: body.point(sg, w), mp.mpf(0))
        Qr = mp.mpf(Q.numerator) / Q.denominator
        p, co = T0[1], T0[2]
        e = 1 if p > 0 else -1
        th = mp.acos(co)
        X = P0[0]
        out[sg] = dict(p=p, co=co, e=e, th=th, X=X, Q=Qr, Y=e * Qr * (1 - co), Z=Qr * abs(p),
                       D=mp.sqrt(X ** 2 + (e * Qr * (1 - co)) ** 2), L=Qr * th, T0x=T0[0], P0y=P0[1])
    dp, dm = out[1], out[-1]
    y = -dm["Y"]
    clear = mp.mpf(c["clear"].numerator) / c["clear"].denominator
    Zs = dp["Z"] + clear
    V = (dm["X"] + dp["X"], dp["Y"] - y, mp.mpf(0))
    D = mp.sqrt(V[0] ** 2 + V[1] ** 2) / 2
    M = ((dm["X"] - dp["X"]) / 2, -(dp["Y"] + y) / 2, mp.mpf(0))
    return body, out, dict(y=y, Zs=Zs, V=V, D=D, M=M)


def conn(d, l, lib=np):
    v = l / d["Q"]
    sv, cv = lib.sin(v), lib.cos(v)
    x = d["X"] + 0 * v
    y = d["Q"] * (d["p"] * sv + d["e"] * d["co"] * (cv - 1))
    z = d["Q"] * (d["e"] * d["p"] * (1 - cv) + d["co"] * sv)
    return x, y, z


def rz(p):
    return (-p[0], -p[1], p[2])


def rx(p):
    return (p[0], -p[1], -p[2])


def shift(p, H):
    return (p[0], p[1], p[2] + H)


def fl(d):
    return {k: (float(v) if not isinstance(v, int) else v) for k, v in d.items()}


def arc_parameter(body, sg, Pn, ds, m=1 << 18):
    u = np.linspace(0.0, 2 * math.pi, m + 1)
    p = np.column_stack(body.point(sg, u))
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    period = s[-1]
    total = period * Pn
    k = int(math.ceil(total / ds))
    target = np.linspace(0.0, total, k + 1)
    turns = np.minimum(np.floor(target / period), Pn - 1)
    return 2 * math.pi * turns + np.interp(target - turns * period, s, u)


def build(c, n, ds):
    body_mp, dd, up = caps_constants(c)
    body = Body(c, np)
    d = {sg: fl(v) for sg, v in dd.items()}
    U = 2 * math.pi * c["P"] * n
    H = float(body_mp.h / body_mp.N * (2 * mp.pi * c["P"] * n))
    y = float(up["y"]); Zs = float(up["Zs"]); D = float(up["D"])
    V = [float(x) for x in up["V"]]; M = [float(x) for x in up["M"]]
    pieces = []

    def add(name, pts):
        pieces.append((name, np.column_stack([np.asarray(a, dtype=float) * np.ones(len(np.atleast_1d(pts[2]))) for a in pts])))

    def grid(a, b, length):
        k = max(2, int(math.ceil(abs(length) / ds)) + 1)
        return np.linspace(a, b, k)

    ua = arc_parameter(body, 1, c["P"] * n, ds)
    ui = arc_parameter(body, -1, c["P"] * n, ds)
    ua[-1] = ui[-1] = U

    def body_piece(name, cc, sg, u):
        add(name, strand(body, cc, sg, u))

    def connector(sg, forward, transform, H0):
        dl = d[sg]
        l = grid(0.0, dl["L"], dl["L"])
        if not forward:
            l = l[::-1]
        p = conn(dl, l)
        p = transform(p)
        return shift(p, H0)

    def vertical(xy, z0, z1, H0):
        z = grid(z0, z1, z1 - z0)
        return (np.full_like(z, xy[0]), np.full_like(z, xy[1]), z + H0)

    def semi_upper(sign, H0):
        th = grid(0.0, math.pi, math.pi * D)
        cx = sign * M[0] + V[0] / 2 * np.cos(th)
        cy = sign * M[1] + V[1] / 2 * np.cos(th)
        return (cx, cy, Zs + D * np.sin(th) + H0)

    def semi_lower(sg):
        dl = d[sg]
        th = grid(math.pi, 0.0, math.pi * dl["D"])
        p = (dl["X"] * np.cos(th), dl["Y"] * np.cos(th), dl["Z"] + dl["D"] * np.sin(th))
        return rx(p)

    dp, dm = d[1], d[-1]
    body_piece("body A outer (c=+1, r=a) upward", 1, 1, ua)
    add("upper connector A outer", connector(1, True, lambda p: p, H))
    add("upper vertical A outer", vertical((dp["X"], dp["Y"]), dp["Z"], Zs, H))
    add("upper semicircle S2 (A outer to B inner)", semi_upper(-1, H))
    add("upper vertical B inner", vertical((-dm["X"], y), Zs, dm["Z"], H))
    add("upper connector B inner (reversed)", connector(-1, False, rz, H))
    body_piece("body B inner (c=-1, r=-i) downward", -1, -1, ui[::-1])
    add("lower connector B inner", connector(-1, True, lambda p: rx(rz(p)), 0.0))
    add("lower semicircle S_- (B inner to A inner)", semi_lower(-1))
    add("lower connector A inner (reversed)", connector(-1, False, rx, 0.0))
    body_piece("body A inner (c=+1, r=-i) upward", 1, -1, ui)
    add("upper connector A inner", connector(-1, True, lambda p: p, H))
    add("upper vertical A inner", vertical((dm["X"], dm["Y"]), dm["Z"], Zs, H))
    add("upper semicircle S1 (A inner to B outer)", semi_upper(1, H))
    add("upper vertical B outer", vertical((-dp["X"], -dp["Y"]), Zs, dp["Z"], H))
    add("upper connector B outer (reversed)", connector(1, False, rz, H))
    body_piece("body B outer (c=-1, r=a) downward", -1, 1, ua[::-1])
    add("lower connector B outer", connector(1, True, lambda p: rx(rz(p)), 0.0))
    add("lower semicircle S_+ (B outer to A outer)", semi_lower(1))
    add("lower connector A outer (reversed)", connector(1, False, rx, 0.0))
    return pieces, dict(H=H, U=U, d=d, y=y, Zs=Zs, D=D, V=V, M=M, dmp=dd, upmp=up, body_mp=body_mp)


def assemble(pieces):
    joins, chunks, start, report = [], [], 0, []
    for k, (name, pts) in enumerate(pieces):
        nxt = pieces[(k + 1) % len(pieces)][1]
        joins.append(float(np.linalg.norm(pts[-1] - nxt[0])))
        body = pts[:-1]
        report.append(dict(piece=name, first_vertex=start, vertices=len(body)))
        chunks.append(body)
        start += len(body)
    return np.vstack(chunks), report, joins


def write(path, X):
    with gzip.open(path, "wt", compresslevel=6) as fh:
        for row in X:
            fh.write("%.17g %.17g %.17g\n" % (row[0], row[1], row[2]))
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("construction")
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--ds", type=float, default=0.01)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    c = load(a.construction)
    pieces, geo = build(c, a.n, a.ds)
    X, report, joins = assemble(pieces)
    crossings = 4 * c["P"] * a.n + 3
    name = Path(a.out) / f"c22b_T2_{crossings}.txt.gz"
    digest = write(name, X)
    manifest = dict(knot=f"T(2,{crossings})", n=a.n, P=c["P"], Q=c["Q"], vertices=len(X),
                    arc_spacing=a.ds, closed=True,
                    note="one closed polygon, plain text, three columns x y z, no header; vertex i is joined to i+1 and the "
                         "last to the first; vertices equally spaced in arc length along each piece (spacing at most "
                         "arc_spacing); units of construction.json, thickness as a tube radius",
                    file=name.name, sha256=digest, pieces=report,
                    max_join_gap=max(joins))
    (Path(a.out) / f"c22b_T2_{crossings}.manifest.json").write_text(json.dumps(manifest, indent=1))
    print(name, len(X), digest, "max join gap", max(joins))


if __name__ == "__main__":
    main()
