# Tao 22a: a tight T(28,55) knot built from a round torus, L / C^(3/4) <= 9.6898 (candidate, unverified)

Constant 22a of Tao's optimization constants (teorth/optimizationproblems) is the largest C22a with L >= C22a c^(3/4) for every knot, L the ropelength (length over thickness, thickness as a tube radius) and c the crossing number. A tight knot bounds it from above.

![22a construction](figures/c22a_views.png)

## Construction

`construction/SCIEL_T2855.txt` is a closed polygon with 6368 vertices, one vertex per line as `x y z` (the first vertex is not repeated; vertex i joins i+1 and the last joins the first). It is a T(28,55) torus knot. It was built without any published coordinates: the search started from a winding of T(p, q) on a round torus (ratio near 37), packed the strands in rows across the cross-section of a solid torus, and tightened that packing. SHA-256 in `construction/SHA256SUMS`.

## Values

Measured with `python3 verify/verify.py construction/SCIEL_T2855.txt 28 55` (NumPy only; output in `verify/verify.log`):

- polygonal length 2328.954127999057
- Rawdon polygonal thickness, as a tube radius: min(minRad, dcsd/2) = min(2.34959006, 2.01035805/2) = 1.0051790238742144 (minRad at each vertex from the two adjacent edge lengths and the turning angle; dcsd over doubly critical pairs of non-adjacent edges, vertex and edge points included)
- ropelength 2316.954564991496
- crossing number of T(28,55): min(28*54, 55*27) = 1485
- ropelength / 1485^(3/4) = 9.685514088999835
- the Alexander polynomial of two generic projections (2364 and 1746 crossings), evaluated modulo 2147483629 at three points, equals that of T(28,55) up to a unit and differs from T(28,57), T(28,53), T(29,55), T(27,55), T(29,57), T(31,20) and T(24,19); this is evidence for the knot type, not a unique identification, and the mirror image is not distinguished

## Refinement and the value claimed

`python3 verify/refine.py 1485 construction/SCIEL_T2855.txt` (output in `verify/refine.log`) measures periodic cubic spline resamplings with 4, 8 and 16 times the vertices at 9.689271, 9.689676 and 9.689701, and uniform arc-length resamplings at 0.05 and 0.02 of the thickness at 9.689552 and 9.689716. These lie slightly above the polygon's own 9.685514, so the value claimed is the largest of them, 9.689716, rounded up to 9.6898.

## Earlier candidate

`earlier/SCIEL_T3120.txt` is the T(31,20) polygon of 9.7519* (17000 vertices) first submitted in teorth PR #529, tightened from A. Klotz's T(31,20) coordinates (PR #497); its checker output is in `earlier/verify_T3120.log` and `earlier/refine_T3120.log`. The T(28,55) above replaces it in that pull request.

## Provenance

Found by SCiEL (CPIL lab, MBZUAI), https://sciel-rsi-cpil.github.io/, with gpt-6.2-sol, in run own_s301 on 3 Dec 2026, in a task that supplies no published coordinates and does not admit T(31,20) or T(19,24). Definitions follow Rawdon and Ridgerunner (Ashton, Cantarella, Piatek, Rawdon). Earlier bounds: D. Niedbala Giroudin, T(24,19), 9.9213 (certified smooth curve); A. Klotz, T(31,20), 9.889* (PR #497). Self-measured and not replayed by a third party.

Authors: Arina Kharlamova, Jikun Kang, Yusheng Zhao, Xue Liu, Bowei He (CPIL lab, MBZUAI).

| File | SHA-256 |
| --- | --- |
| construction/SCIEL_T2855.txt | 2153d0de3f2bb627114b3da37aeda72c701cb9c1529c65e3c5f37ccdd2c55f4b |
| verify/verify.py | 9420106ff1136fcd07cb000b9ca2c6cf84470091fa692df69d048ba846022962 |
| verify/refine.py | f3af84589f7d122878eedcf123c06b9962ef450d5496c4b42064541dda61fd87 |
| verify/verify.log | 42edce20d7d86307c482cc54d573a2631954415693da854d94d280b909fa5df6 |
| verify/refine.log | 9d10da95ccc9449bd6ac474d542798ff733ceaf5663520eee6637010f7dff279 |
