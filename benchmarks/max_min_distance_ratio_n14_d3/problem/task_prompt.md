Maximum-to-minimum distance ratio n=14 d=3

Place 14 distinct points in three-dimensional Euclidean space to minimize the squared ratio of maximum to minimum pairwise distance.

Interface: construct() -> array of shape (n, d): n distinct points; score is (max pairwise distance / min pairwise distance)^2

The evaluator measures the raw value (lower is better). The search score is seed/value, so 1.0 equals the seed program and above 1.0 is an improvement; an invalid result, an exception or a timeout scores 0. Keep the function names and signatures of the seed program. Each evaluation must finish within 120 s. Python standard library, NumPy and SciPy are available.
