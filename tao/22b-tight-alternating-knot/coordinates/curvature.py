import math
import sys

import mpmath as mp
import numpy as np

import gen


def derivs(b, sg, u, lib=np):
    cf = b.cf[sg]
    r = sum(a * lib.cos(k * u) for k, a in enumerate(cf)) * sg
    r1 = sum(-a * k * lib.sin(k * u) for k, a in enumerate(cf)) * sg
    r2 = sum(-a * k * k * lib.cos(k * u) for k, a in enumerate(cf)) * sg
    v = u + sum(p * lib.sin(k * u) for k, p in enumerate(b.ph, 1))
    v1 = 1 + sum(p * k * lib.cos(k * u) for k, p in enumerate(b.ph, 1))
    v2 = sum(-p * k * k * lib.sin(k * u) for k, p in enumerate(b.ph, 1))
    cv, sv = lib.cos(v), lib.sin(v)
    k = b.h / b.sq
    A, B = b.R - r * cv, k * r * sv
    A1 = -(r1 * cv - r * sv * v1)
    A2 = -(r2 * cv - 2 * r1 * sv * v1 - r * cv * v1 ** 2 - r * sv * v2)
    B1 = k * (r1 * sv + r * cv * v1)
    B2 = k * (r2 * sv + 2 * r1 * cv * v1 - r * sv * v1 ** 2 + r * cv * v2)
    N = b.N
    x1, y1 = A1 - B / N, B1 + A / N
    x2, y2 = A2 - 2 * B1 / N - A / N ** 2, B2 + 2 * A1 / N - B / N ** 2
    z1 = b.h / N - (b.R / b.sq) * (r1 * sv + r * cv * v1)
    z2 = -(b.R / b.sq) * (r2 * sv + 2 * r1 * cv * v1 - r * sv * v1 ** 2 + r * cv * v2)
    return (x1, y1, z1), (x2, y2, z2)


def kappa(b, sg, u, lib=np):
    (x1, y1, z1), (x2, y2, z2) = derivs(b, sg, u, lib)
    cx, cy, cz = y1 * z2 - z1 * y2, z1 * x2 - x1 * z2, x1 * y2 - y1 * x2
    return lib.sqrt(cx * cx + cy * cy + cz * cz) / lib.sqrt(x1 * x1 + y1 * y1 + z1 * z1) ** 3


def main(path):
    c = gen.load(path)
    bn, bm = gen.Body(c, np), gen.Body(c, mp)
    mp.mp.dps = 40
    out = {}
    for sg in (1, -1):
        m = 1 << 22
        u = np.linspace(0, 2 * math.pi, m, endpoint=False)
        k = np.concatenate([kappa(bn, sg, u[i:i + (1 << 18)]) for i in range(0, m, 1 << 18)])
        top = np.argsort(-k)[:50]
        best = None
        for i in top:
            lo, hi = mp.mpf(u[i]) - mp.mpf(4 * math.pi) / m, mp.mpf(u[i]) + mp.mpf(4 * math.pi) / m
            for _ in range(80):
                m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
                if kappa(bm, sg, m1, mp) > kappa(bm, sg, m2, mp):
                    hi = m2
                else:
                    lo = m1
            val = kappa(bm, sg, (lo + hi) / 2, mp)
            if best is None or val > best[0]:
                best = (val, (lo + hi) / 2)
        out[sg] = (float(1 / k.max()), mp.nstr(1 / best[0], 15), mp.nstr(best[1], 12))
        print("strand", "outer" if sg == 1 else "inner", "grid min radius", out[sg][0], "refined", out[sg][1], "at u", out[sg][2])


if __name__ == "__main__":
    main(sys.argv[1])
