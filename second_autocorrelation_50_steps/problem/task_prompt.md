Second autocorrelation inequality

Choose 50 nonnegative step heights h on equal intervals of [-1/4, 1/4].

The evaluator computes exactly this value, a lower bound on the constant C2, and higher is better. With g = np.convolve(h, h), m = len(g), and y = [0, g[0], ..., g[m-1], 0] on the equally spaced points np.linspace(-0.5, 0.5, m + 2) with spacing w:

    l2 = sum over i in 0..m of (w / 3) * (y[i]^2 + y[i] * y[i+1] + y[i+1]^2)
    norm_1 = sum(abs(g)) / (m + 1)
    norm_inf = max(abs(g))
    value = l2 / (norm_1 * norm_inf)

The heights must be finite and nonnegative. The seed is 50 equal heights.

Interface: construct() -> sequence of 50 nonnegative step heights.

The evaluator measures the raw value (higher is better). The search score is value/seed, so 1.0 equals the seed program and above 1.0 is an improvement; an invalid result, an exception or a timeout scores 0. Keep the function names and signatures of the seed program. Each evaluation must finish within 120 s. Python standard library, NumPy and SciPy are available.
