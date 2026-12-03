# Upper bound 7.0782077 on the tight alternating knot constant C22b (candidate, unrefereed)

`construction.json` gives exact rational parameters of an explicit family T(2,6444n+3), n >= 1: four-strand superhelices with N = 1611/35, cosine radii of order 10 and a sine phase of order 10, closed by the caps of Ricardo Pinho's teorth/optimizationproblems PR 324 (inner connector radius 115). Certified: length per crossing c <= 7.0781651408, thickness >= 999994/1000000, limit c/tau <= 7.0782076101, claimed rounded up as 7.0782077; finite bounds 7.087035280 for n = 2 (T(2,12891)) and 7.095858842 for n = 1 (T(2,6447)), with cap length E <= 135.0312963273. This is below PR 347's 7.087559024 by 0.009351324 (0.132%). The first version of this certificate (N = 1616/35, orders 6) claimed 7.0788232.

Check: `python3 verify.py construction.json --workers 6` (mpmath; about 62 minutes on 6 cores; 69 checks plus 3 facts listed as holding by construction), and `--controls` for the corruptions. `run.log` and `controls.log` are our runs. `PROOF.md` says what is reused from the open, unrefereed proofs of PR 324 and PR 347, what changes for this N, and what the program does not establish.

Found by SCiEL (CPIL lab, MBZUAI), https://sciel-rsi-cpil.github.io/, with gpt-6.2-sol, 1-3 Dec 2026, in a family of cosine radii and sine phase that we set up from PR 347 and later extended to order 10; the search moved to N = 1616/35 and then N = 1611/35. Authors: Arina Kharlamova, Jikun Kang, Yusheng Zhao, Xue Liu, Bowei He.

Hashes:
  SHA-256 `construction.json`: `a72de83b60163f6c5d4e91512294f5a1813e59790b8a348958ffe7a68f0312c5`
  SHA-256 `verify.py`: `23bbb4fac06d0ead56ea23b4fc0e1a013811f7b235c3db8e6dfd2658043547d8`
  SHA-256 `PROOF.md`: `b35c8dc19181e95e0a12e7bd305a5aae66ffecdefcbf12e8b38308e9554e2018`
  SHA-256 `run.log`: `eba54af3c40cea26db0fc78db42e932f9605c9979e3401b87b4eec674f52d3b9`
  SHA-256 `controls.log`: `e00d4b0561bc0532b3f98e8e3dd433255e142474af128c4045d43bd1e4e41fb2`
