Matrix multiplication 2,2,15

Find a rank-minimal exact tensor decomposition for multiplying a 2 by 2 matrix by a 2 by 15 matrix. The output factor follows the official trace convention W[k*n+i,r].

Interface: construct() -> {'U', 'V', 'W'}: factor matrices of shapes (n*m, rank), (m*p, rank), (p*n, rank) with integer/half-integer entries that exactly decompose the matrix multiplication tensor; score is the rank

The evaluator measures the raw value (lower is better). The search score is seed/value, so 1.0 equals the seed program and above 1.0 is an improvement; an invalid result, an exception or a timeout scores 0. Keep the function names and signatures of the seed program. Each evaluation must finish within 120 s. Python standard library, NumPy and SciPy are available.
