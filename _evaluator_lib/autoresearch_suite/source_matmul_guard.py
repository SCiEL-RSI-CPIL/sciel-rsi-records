"""Validate the fixed matrix-multiplication contract before the upstream check."""
from numbers import Integral
import numpy as np


def protect_verifier(module):
    original = module.verify_tensor_decomposition
    def verified(decomposition, n, m, p, rank):
        if any(isinstance(value, bool) or not isinstance(value, Integral) for value in (n, m, p)) or (n, m, p) != (2, 4, 5):
            raise ValueError('The fixed tensor dimensions must be exactly (2, 4, 5)')
        if isinstance(rank, bool) or not isinstance(rank, Integral) or rank <= 0:
            raise ValueError('Rank must be a positive integer')
        if not isinstance(decomposition, (tuple, list)) or len(decomposition) != 3:
            raise ValueError('Return three nonempty factor matrices')
        for factor, rows in zip(decomposition, (8, 20, 10)):
            if not isinstance(factor, np.ndarray) or factor.shape != (rows, rank) or factor.size == 0:
                raise ValueError('Factor shapes must be (8,rank), (20,rank), and (10,rank)')
            if np.iscomplexobj(factor) or not np.issubdtype(factor.dtype, np.number) or not np.isfinite(factor).all():
                raise ValueError('Factors must contain finite real numbers')
        return original(decomposition, n, m, p, rank)
    module.verify_tensor_decomposition = verified
