# Coordinates of the 22b superhelix knots T(2,6447) and T(2,12891)

Explicit closed polygons for the construction of teorth/optimizationproblems PR #506 (candidate, unrefereed): the
superhelix family T(2,6444n+3) at N = 1611/35, with n = 1 (T(2,6447)) and n = 2 (T(2,12891)). The exact construction
is `construction.json` of the certificate (https://doi.org/10.5281/zenodo.24776614); these files are a
discretisation of that smooth curve.

## Files

| File | Knot | Vertices |
| --- | --- | --- |
| `c22b_T2_6447.txt.xz` | T(2,6447), n = 1 | 4,574,683 |
| `c22b_T2_12891.txt.gz` (not stored; `python3 gen.py` regenerates it, SHA-256 in the manifest) | T(2,12891), n = 2 | 9,135,853 |

Plain text (xz here, gzip in the archive the manifests describe), three columns `x y z` per line, no header, 17 significant digits. Each file is one
closed polygon: vertex i is joined to vertex i+1 and the last vertex to the first (the first vertex is not repeated).
Vertices are equally spaced in arc length along each of the 20 pieces (spacing at most 0.01; edges between 0.00995
and 0.01). Units are those of `construction.json`; thickness is a tube **radius** (tube diameter about 2), so
ropelength = length / thickness radius. In the diameter convention every ropelength below halves. The
`*.manifest.json` files give the piece order with first vertex and vertex count of each piece, and the SHA-256.

Piece order: body A outer (c=+1, r=a) upward; upper connector, vertical, semicircle S2 to B inner, vertical,
connector; body B inner downward; lower cap B inner to A inner (connector, semicircle, connector); body A inner
upward; upper cap S1 to B outer; body B outer downward; lower cap B outer to A outer. The caps are those of PR 324
section 4 with Q+ = 15/2, Q- = 115 and clearance 21/10.

## Measurements of the polygons themselves

Polygonal thickness is Rawdon's: the minimum of MinRad (min(|e_i|, |e_i+1|) / (2 tan(theta_i/2)) over vertices) and
half the least distance between edges more than pi tau apart along the curve.

| Quantity | T(2,6447) | T(2,12891) |
| --- | --- | --- |
| polygon length | 45746.67190 | 91358.31252 |
| MinRad | 1.0008091 | 1.0008091 |
| least non-local edge-edge distance | 1.99998806 | 1.99998806 |
| edge pairs closer than 2 tau | 0 | 0 |
| polygonal thickness (radius) | 0.99999403 >= tau = 0.999994 | 0.99999403 >= tau |
| polygon ropelength per crossing, length / (thickness crossings) | 7.0958500 | 7.0870265 |
| certified bound for the smooth curve (certificate) | 7.095858842 | 7.087035280 |
| largest gap at the 20 joins (generator) | 8.5e-14 | 1.7e-13 |
| largest turning angle at a join / inside a piece (rad) | 0.0025 / 0.0100 | 0.0025 / 0.0100 |
| determinant of a projection onto (7X+Y, Z) from a coarser polygon of the same curve | 6447 | 12891 |
| crossings of that projection | 9056 | 18108 |

The crossing count depends on the projection direction and is not the crossing number; the knot type rests on the
certificate (block braid action and closure determinants). The smooth curve has thickness radius 0.99999495 (inner
strand curvature) and length per crossing 7.0781651406; the certificate's 7.0781651408 is a certified upper bound
of that value, which is why the two documents differ in the tenth digit.

Coarser polygons do not keep the stated ropelength: with 256 points per period uniform in the parameter (1.66
million vertices for n = 1) chords of the outer strand sag towards the inner strand and the polygonal thickness drops
to 0.99992. `gen.py construction.json --n N --ds S` regenerates the polygons (spacing S in arc length);
`validate.py construction.json manifest.json` repeats the measurements above.

These checks are floating point and were written by the same team as the construction; the rigorous statements are
those of the certificate.

## SHA-256

| File | Bytes | SHA-256 |
| --- | --- | --- |
| `c22b_T2_6447.txt.gz` (archive copy) | 117683731 | `cea50d1e26ff3c30caceb35325867b6d6e8c699c485ed2fcc18a193b9fbd9edd` |
| `c22b_T2_6447.txt.xz` (this folder) | 84847736 | `f4be71f0052db64ffc721ebf1f56aff6457683d8beb67652ffe20f57fdd672f8` |
| uncompressed text of either | | `60c3cc91e490a23219894abd113f5c9f48ef828ff6932d8852684f95a76f8f96` |
| `c22b_T2_12891.txt.gz` | 234527477 | `0bbbe8a28064b0f5d238b5431f3b0e83416de1b8a533c618b2eb26068a3336aa` |
| `c22b_T2_6447.manifest.json` | 2616 | `1996669c4bf2f997260f7912009b8ff7b0e8514972fb0e486feaa5e7648b4008` |
| `c22b_T2_12891.manifest.json` | 2619 | `9de746d08cf5f0bb89703345dfb9786c2f4e87cfbee1ee1eeec638d2c91ee8d2` |
| `validation_T2_6447.json` | 1086 | `a69fe7e690430556398fc572d51ef870477cb1071a2eea5a17b3d1d6277a76be` |
| `validation_T2_12891.json` | 1090 | `f666cf2189b47208f57a13223be6a142a2791b7071ed6636ab6895beb898c3ac` |
| `gen.py` | 8844 | `6659475764513fc5977177546d348fe6fbe09f8413994c6c70676b737b30c188` |
| `validate.py` | 8280 | `bcd3a707feeb513e47dbcebbf2b37966c235168b3f5f0cf7b17c45849742a3f1` |
| `curvature.py` | 2548 | `7215a98adfe8958dc45134f56dbd4291c345271ac65707dc968f29197c958aa3` |
