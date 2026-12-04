# Tao 22a: a tight T(28,55) knot built from a round torus, L / C^(3/4) <= 9.6803 (candidate, unverified)

Constant 22a of Tao's optimization constants (teorth/optimizationproblems) is the largest C22a with L >= C22a c^(3/4) for every knot, L the ropelength (length over thickness, thickness as a tube radius) and c the crossing number. A tight knot bounds it from above.

![22a construction](figures/c22a_views.png)

## Construction

`construction/SCIEL_T2855.txt` is a closed polygon with 13700 vertices, one vertex per line as `x y z` (the first vertex is not repeated; vertex i joins i+1 and the last joins the first). It is a T(28,55) torus knot. It was built without any published coordinates: the search started from a winding of T(p, q) on a round torus (ratio near 37), packed the strands in rows across the cross-section of a solid torus, and tightened that packing. SHA-256 in `construction/SHA256SUMS`.

## Values

Measured with `python3 verify/verify.py construction/SCIEL_T2855.txt 28 55` (NumPy only; output in `verify/verify.log`):

- polygonal length 2322.212229704423
- Rawdon polygonal thickness, as a tube radius: min(minRad, dcsd/2) = min(2.30087136, 2.00562592/2) = 1.0028129590412707 (minRad at each vertex from the two adjacent edge lengths and the turning angle; dcsd over doubly critical pairs of non-adjacent edges, vertex and edge points included)
- ropelength 2315.6982653321024
- crossing number of T(28,55): min(28*54, 55*27) = 1485
- ropelength / 1485^(3/4) = 9.680262407229757, claimed rounded up as 9.6803
- the Alexander polynomial of two generic projections (2364 and 1746 crossings), evaluated modulo 2147483629 at three points, equals that of T(28,55) up to a unit and differs from T(28,57), T(28,53), T(29,55), T(27,55), T(29,57), T(31,20) and T(24,19); this is evidence for the knot type, not a unique identification, and the mirror image is not distinguished

## Refinement

`python3 verify/refine.py 1485 construction/SCIEL_T2855.txt` (output in `verify/refine.log`) measures periodic cubic spline resamplings with 4, 8 and 16 times the vertices at 9.680226, 9.680210 and 9.680202, and uniform arc-length resamplings at 0.05 and 0.02 of the thickness at 9.680203 and 9.680214, all below the polygon's own 9.680262. The value does not come from long edges hiding curvature.

## Earlier candidate

`earlier/SCIEL_T3120.txt` is the T(31,20) polygon of 9.7519* (17000 vertices) first submitted in teorth PR #529, tightened from A. Klotz's T(31,20) coordinates (PR #497); its checker output is in `earlier/verify_T3120.log` and `earlier/refine_T3120.log`. The T(28,55) above replaces it in that pull request.

## Provenance

Found by SCiEL (CPIL lab, MBZUAI), https://sciel-rsi-cpil.github.io/, in run own_s301 on 3 Dec 2026, in a task that supplies no published coordinates and does not admit T(31,20) or T(19,24). Definitions follow Rawdon and Ridgerunner (Ashton, Cantarella, Piatek, Rawdon). Earlier bounds: D. Niedbala Giroudin, T(24,19), 9.9213 (certified smooth curve); A. Klotz, T(31,20), 9.889* (PR #497). Self-measured and not replayed by a third party.

Authors: Arina Kharlamova, Jikun Kang, Yusheng Zhao, Xue Liu, Bowei He (CPIL lab, MBZUAI).

| File | SHA-256 |
| --- | --- |
| construction/SCIEL_T2855.txt | 2e0f92f29a3227ff8d3c225c2caa1f1f17d66a5d98c17c41b110541e0d190a6b |
| verify/verify.py | 9420106ff1136fcd07cb000b9ca2c6cf84470091fa692df69d048ba846022962 |
| verify/refine.py | f3af84589f7d122878eedcf123c06b9962ef450d5496c4b42064541dda61fd87 |
| verify/verify.log | 8ce662a329e1e2f59bcc1a056652289c4e7e7c9ccc1ee8e4fbce91807f305507 |
| verify/refine.log | 49f50c1e7d9ab9b959e103ba24204dd30f6feee5e55b3c659c49eec25bbdd9ab |
