# Tao 22a: a tighter T(31,20) knot, L / C^(3/4) <= 9.7519 (candidate, unverified)

Constant 22a of Tao's optimization constants (teorth/optimizationproblems) is the largest C22a with L >= C22a c^(3/4) for every knot, L the ropelength (length over thickness, thickness as a tube radius) and c the crossing number. A tight knot bounds it from above.


![22a construction](figures/c22a_views.png)

## Construction

`construction/SCIEL_T3120.txt` is a closed polygon with 17000 vertices, one vertex per line as `x y z` (the first vertex is not repeated; vertex i joins i+1 and the last joins the first), the layout of A. Klotz's `T3120final.txt` (teorth PR #497, github.com/aklotzlb/22a_9.889). It is a T(31,20) torus knot. SHA-256 in `construction/SHA256SUMS`.

## Values

Measured with `python3 verify/verify.py construction/SCIEL_T3120.txt 31 20` (NumPy only; output in `verify/verify.log`):

- polygonal length 1166.9274602976473
- Rawdon polygonal thickness, as a tube radius: min(minRad, dcsd/2) = min(2.01357822, 2.00170627/2) = 1.0008531346283178 (minRad at each vertex from the two adjacent edge lengths and the turning angle; dcsd over doubly critical pairs of non-adjacent edges, vertex and edge points included)
- ropelength 1165.9327626835118
- crossing number of T(31,20): min(31*19, 20*30) = 589
- ropelength / 589^(3/4) = 9.75185050681971, claimed rounded up as 9.7519
- the Alexander polynomial of two generic projections (691 and 614 crossings), evaluated modulo 2147483629 at three points, equals that of T(31,20) up to a unit and differs from T(31,21), T(29,20), T(31,19) and T(19,24); this is evidence for the knot type, not a unique identification, and the mirror image is not distinguished

The same checker gives 9.88836976898869 on Klotz's `T3120final.txt` (his claim 9.889). His verifier `TightKnotVerifier.py` (function `polygon_thickness`) uses the same definition of polygonal thickness.

## Refinement

`verify/refine.log`: periodic cubic spline resamplings with 4, 8 and 16 times the vertices give 9.75154, 9.75153 and 9.75153, and uniform arc-length resamplings at 0.05 and 0.02 of the thickness give 9.75170 and 9.75152, all below the polygon's own 9.75185. Klotz's polygon goes from 9.88837 to 9.8949 under the same operations. The value does not come from long edges hiding curvature.

## Provenance

Found by SCiEL (CPIL lab, MBZUAI), https://sciel-rsi-cpil.github.io/, with gpt-6.2-sol, in run tkn_s102 on 3 Dec 2026, starting from Klotz's T(31,20) coordinates; the search programs tighten the polygon against its polygonal thickness and a spline refinement of it. Definitions follow Rawdon and Ridgerunner (Ashton, Cantarella, Piatek, Rawdon). Earlier bounds: D. Niedbala Giroudin, T(24,19), 9.9213 (certified smooth curve); A. Klotz, T(31,20), 9.889* (PR #497). Self-measured and not replayed by a third party.

Authors: Arina Kharlamova, Jikun Kang, Yusheng Zhao, Xue Liu, Bowei He (CPIL lab, MBZUAI).

| File | SHA-256 |
| --- | --- |
| construction/SCIEL_T3120.txt | ddd6e2af879aa7b50f333803683c29b882f8308a3d8c762818083532786c3c21 |
| verify/verify.py | 82c17e0588990f65cb3da3e4d7fa1ede30f6fba59ae3f754c5fecc27de5be31c |
| verify/verify.log | f817cd2e427c2c8598c1227a139e5dd30fc2b5ea2bdd06c45418689a46026676 |
| verify/refine.log | 0e25a65798b92086d13eecdbceaf155e7755109647f4f47a3590ba60eeaaab42 |
