# C22b <= 7.0782077: proof note for phase-modulated superhelices with N = 1611/35

Candidate and unrefereed. The construction is Huh-Kim-Oh's four-strand superhelix [Huh2018] with the unequal radii of Y. Li and Claude Opus 5.5 [Claude2026], closed by R. Pinho's caps (PR 324) and phase-modulated as in his PR 347; the phase modulation is his idea, here extended to order 10 at a different twist ratio. This note relies on the open, unrefereed proofs of teorth/optimizationproblems PR 324 and PR 347 (R. Pinho; rpinho/math-certificates, c22b/round1 and c22b/round4) and is not independent of them. `verify.py` checks the finite inequalities. The prose steps below are not machine-checked.

## 1. Construction

All values are exact rationals in `construction.json`: P=1611, Q=35, N=P/Q, R, h, thickness target tau=999994/1000000, cap constants Q_+=15/2, Q_-=115, clearance 21/10. Put s=sqrt(R^2+h^2), u=Nt. Let

    a(u) = sum_{k=0..10} a_k cos ku,   i(u) = sum_{k=0..10} i_k cos ku,   v(u) = u + sum_{k=1..10} p_k sin ku,

and let r(u) stand for a(u) or -i(u). The c=+1 strands are

    P_r(u) = rot_{u/N}( R - r(u) cos v(u), (h/s) r(u) sin v(u) ) + ( (h/N) u - (R/s) r(u) sin v(u) ) e_z,

and the c=-1 strands are their rotation by pi about Z. This is the parametrisation of PR 347 (round 4, PROOF.md, "Exact body and closure") with its scale lambda replaced by working at thickness tau directly, and with ten radius and phase orders instead of six and four. The body is u in [0, 2 pi P n].

Two exact properties survive modulation and are all the closure argument needs.

- Screw symmetry. r and v(u) - u have period 2 pi in u, so u -> u+2 pi is a rotation by 2 pi/N plus a translation by 2 pi h/N, common to all four strands. P such steps are a pure vertical translation by 2 pi Q h, and the four endpoint labels return.
- Reversal symmetry. r is even and v is odd, so X(u) is even and Y(u), Z(u) are odd: P_r(-u) is the rotation by pi about the X axis of P_r(u). At u=0, r'(0)=0 and v(0)=0, so Y=0, X=R-r(0), and the unit tangent lies in the plane X=const (checked exactly: its X component is the interval [0,0]).

## 2. What is reused, and what changes for N = 1611/35

| Item | Source | Why it transfers |
| --- | --- | --- |
| Cap algebra: connector (C1), nested lower cap (C2), swapped upper cap (C3), d_planes (C4), cap length | PR 324 §4; PR 347 | Uses only the end position and the actual end tangent at u=0. All inequalities are recomputed at tau with that tangent. One sign differs, see below. |
| Tangle identification: colour rule, U, V, cap actions q=2p and q=-p, (T), fraction -1/(4Pn+3), rational tangle classification | PR 324 §5 | Depends on the body only through its block action and endpoint order, and on the caps through the depth signs at their crossings, rechecked below. |
| Crossing number of the reduced alternating T(2,4Pn+3) diagram | PR 324 §5 | Unchanged; a statement about the knot type. |
| Piece-pair exhaustion (20 pieces, 210 pairs) | PR 324 App. E | Same pieces; enumerated by the program (§4). |
| Short-arc fact, Cantarella-Kusner-Sullivan thickness characterisation, different-bundle axis bound | PR 324 §2 | Scaled to tau. |

The changes, all checked by `verify.py`:

**Inner end tangent sign.** PR 324 checks p_a > 0 and p_-i < 0. Here the phase gives v'(0) = 1 + sum k p_k = 0.8391, and the inner end tangent leans the other way: p_-i = +0.0196, so e_-i = +1 and the inner connector ends at Y_- = +0.0221 instead of below zero. Its height gain is Z_- = Q_- |p_-i|; with PR 324's Q_- = 63/2 that is 0.62, below the needed 2 tau, so we take Q_- = 115, giving Z_- = 2.256 and an inner connector of length 2.256. (The first version of this certificate, N = 1616/35, used Q_- = 142; here 142 would give Z_- = 2.79 and break Z_+ > Z_- + D_- + 2 tau, so Q_- is lowered.) Nothing else in the cap construction changes. PR 324 uses the sign of Y_- only through these facts, which we check in sign-free form:

- Upper cap (C3) with y = -Y_- signed: the definitions of S1, S2, M, V and the plane distance d_planes = 2(X_- Y_+ + X_+ y)/|V| are algebraic in y. The single projected crossing has depths -(Y_+ + y)/2 - vY dX/(2uX) and its negative, with vY = Y_+ - y. Both signs are as in PR 324 when Y_+ > |y|, which is checked ("Y+ > |y|"). So S2 is over S1 and the upper cap colouring is q = -p as before. d_planes > 2 tau is checked.
- Lower nested template: the - semicircle meets the two + connector lines at X = +-X_+, where its Y coordinate is +-Y_- X_+/X_-, of absolute value below |Y_-|. The + connector there has height at least Z_- (it lies in the window Z_- .. Z_- + D_-, checked by Z_+ > Z_- + D_- + 2 tau), and along a connector Y and Z both increase. The program finds a rational angle on the + connector with height below Z_- and Y above |Y_-| ("lower clasp depths"). So the + connector is over at the right crossing and under at the left one, exactly as in PR 324, and the lower cap colouring is q = 2p.
- The inner semicircle self-pair uses only X_- (1 - cos theta) >= X_- > 2 tau, with no condition on Y_-, as in PR 324.

**Outer short arc.** The phase raises the outer speed to Va <= 2.1096, so 3/2 Va < pi tau fails. We use 7/5 instead: 7/5 Va < pi tau is checked, and the outer self cover runs over delta in [7/5, 9].

**Radius bound.** rmax is the supremum of |r| over [0, 2 pi] from interval values on 16384 cells, not the sum of coefficient moduli.

**Length.** Pinho's Taylor bound and our earlier Cauchy-Schwarz bound are replaced by the midpoint rule with its exact remainder: on each of 16384 cells of [0, 2 pi] per strand, int f <= w f(m) + w^3/24 sup f'', with f = |P'| and sup f'' from interval values of P', P'', P''' on the cell (f'' = g''/(2f) - g'^2/(4 f^3), g = |P'|^2, f > 0 by Z' > 0). Then c = (1/2) sum over both strands.

**Knot type.** Z is strictly increasing in u for both strands (checked on a cover of a period), so each height x in [0,1] of a block has one inverse phase, bracketed by a rational pair with interval signs. With F = 7X + Y and depth G = 7Y - X, bisection in x isolates every zero of Fa - Fi, Fa + Fi, Fa, Fi. A leaf is empty if F excludes 0, or if dF/dx excludes 0 and the end signs agree; it holds one simple zero if dF/dx excludes 0 and the end signs differ. Brackets are refined to width 2^-48 and must be strictly ordered. Each swap must be of adjacent lanes with a certain depth sign. This is the code of our PR 342 certificate, extended to the phase. As a control the same code is run on PR 347's exact parameters and must give its published 1088 events and 1868 crossings. For the candidate it must give the identity permutation and action [[1,0],[4P,1]] = [[1,0],[6444,1]]. The Fox-colouring determinants of the closures for n = 1, 2, 3, computed from the physical word, must be 4Pn+3. With M = I + J, J^2 = 0, (T) gives K_n = T(2, 6444n+3) up to mirror, for every n >= 1; the cap matchings give one component.

There is no isotopy route as in PR 342: N differs from PR 324 and PR 347, so the direct word is the only route.

## 3. Thickness at tau

PR 347 certifies thickness >= 1 after a uniform scale. We check everything directly at tau: distances > 2 tau, curvature < 1/tau (|v|^6 > tau^2 |v x a|^2), arcs < pi tau. The binding constraint is curvature: the least curvature radius of the inner strand is about 0.99999495, so tau = 0.999994 has margin about 9.5e-7; the least body distance between the two strands of a bundle is about 1.9999964, and R - rmax >= 0.9999983.

## 4. Piece-pair exhaustion

Pieces: 4 body strands; lower cap 4 connectors, 2 semicircles; upper cap 4 connectors, 4 vertical extensions, 2 semicircles. That is 20 pieces and 210 unordered pairs. `classify` in `verify.py` enumerates the pairs and gives each its named checks; the run fails unless each named check passed in that run and the block counts match (body 10, body/lower 24, body/upper 40, lower 21, upper 55, lower/upper 60). The mapping is the one of our PR 342 note, with the outer short arc 7/5 Va. It was written by hand and is part of what a referee should read.

Every curvature on a piece is <= 1/tau: body checked, connectors 1/Q_r, semicircles 1/D_r and 1/D, lines 0. Joins are C^1 with exact tangent match, so the curve is C^{1,1}. These pair statements exclude every doubly critical pair at distance < 2 tau and any self-intersection, and Cantarella-Kusner-Sullivan gives thickness >= tau for the closed curve, for every n.

## 5. Bound

The curve K_n has length L_n <= c (6444 n) + E with E < 150 (135.0313), and thickness >= tau. So

    Rop(K_n) / Cr(K_n) <= (c 6444 n + E) / (tau (6444 n + 3)) -> c / tau <= 7.0782076101 < 7.0782077.

At n = 1, T(2, 6447): Rop / Cr <= 7.095858842.

## 6. What the program does not establish

- The analytic reductions: short-arc fact, Cantarella-Kusner-Sullivan characterisation, the different-bundle axis bound, screw and reversal symmetry, the assignment of piece pairs to checks, and the cap crossing analysis above.
- The rational tangle classification and crossing-number theorems, and the claim that the cap diagrams are the rational tangles of PR 324 §5 (here with the inner end tangent sign changed as described).
- `verify.py` was written by the same team as the search and checks this implementation; it is not an independent check of the mathematics. It uses mpmath intervals, not Arb. It does not run or import PR 324's or PR 347's code. No human has verified it line by line and no independent referee has checked it.
