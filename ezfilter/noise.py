import numpy as np

from . import _checks

class _BaseNoise():
    def __init__(self):
        return

class StationaryGaussianWhiteNoise(_BaseNoise):
    def __init__(self, n=1, mu=0, cov=1, seed=None):
        # Input checking
        if not(seed is None):
            _checks.is_int
        
        _checks.is_strict_pos_int(n, "n")
        self.n = n

        if self.n == 1:
            _checks.is_num(mu, "mu")
            _checks.is_pos_num(cov, "cov")
            self.mu = mu
            self.cov = cov
        else:
            _checks.is_vec(mu, "mu")
            if mu.size != self.n:
                raise ValueError(f"'mu' should have size {self.n} but has size {mu.size} instead.")
            self.mu = mu

            _checks.is_square_mat(cov, "cov")
            if cov.shape[0] != self.n:
                raise ValueError(f"'cov' should have shape ({self.n}, {self.n}) but has shape {cov.shape} instead.")
            if not np.all(np.linalg.eigvals(cov) >= 0):
                raise ValueError(f"'cov' should be positive semi-definite.")
            self.cov = cov
        
        self.rng = np.random.default_rng(seed=seed)

        return
    
    def sample(self, k=1):
        # Check input
        _checks.is_strict_pos_int(k, "k")

        # Generate noise
        if self.n == 1:
            res = self.rng.standard_normal(size=k) * np.sqrt(self.cov) + self.mu
            if k == 1:
                res = res.reshape((1, ))
            else:
                res = res.reshape((1, -1))
        else:
            res = self.rng.multivariate_normal(self.mu, self.cov, size=k)
            if k == 1:
                res = res.squeeze()
            else:
                res = res.transpose()

        return res