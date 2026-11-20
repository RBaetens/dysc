import numpy as np

from . import _checks

class _BaseNoise():
    """A base class to enable type checking for noise in general.
    All noise has samples of a specified size n and optionally gets 
    a specified seed. All child classes should provide a method 
    named 'sample'.
    """

    def __init__(self, n=1):
        _checks.is_strict_pos_int(n, "n")
        self.n = n
        return

class StationaryGaussianWhiteNoise(_BaseNoise):
    """Stationary Gaussian white noise process.

    This process can be sampled to generate sequences of noise for 
    simulations. 

    ### Parameters
    - n: int (Optional)

        Number of components of each noise sample. Each sample is a 
        a 1D array of size n. Default is 1. 

    - mu: scalar or array (Optional)

        Expected value or bias of the noise. Should be a numerical 
        scalar or a 1D array of size n of numerical scalars. 
        Default is 0. 

    - cov: scalar or array (Optional)

        Autocovariance of the noise. Should be a strictly positive 
        scalar for n=1 or a square, positive definite matrix for n>1. 

    - seed: None or int (Optional)

        Seed passed to random number generator. Default is None
    
    ### Attributes
    - rng: numpy.random.default_rng(seed=seed)

        Random number generator used to draw samples.
    """

    def __init__(self, n=1, mu=0, cov=1, seed=None):
        # _BaseNoise to assign sample array size
        super().__init__(n=n)

        # Input checking
        if not(seed is None):
            _checks.is_int(seed, "seed")
        self.seed = seed

        if self.n == 1:
            _checks.is_num(mu, "mu")
            _checks.is_strict_pos_num(cov, "cov")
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
        """Generate k samples of the noise process.

        ### Parameters
        - k: int (Optional)

            Amount of samples to generate. Default is 1.
        
        ### Returns
        - samples: array

            Numpy array of floats of shape (n, k).
        """

        # Check input
        _checks.is_strict_pos_int(k, "k")

        # Generate noise
        if self.n == 1:
            samples = self.rng.standard_normal(size=k) * np.sqrt(self.cov) + self.mu
            if k == 1:
                samples = samples.reshape((1, ))
            else:
                samples = samples.reshape((1, -1))
        else:
            samples = self.rng.multivariate_normal(self.mu, self.cov, size=k)
            if k == 1:
                samples = samples.squeeze()
            else:
                samples = samples.transpose()

        return samples

    def reset(self, new_seed=None):
        """Reset the random number generator.

        ### Parameters
        - new_seed: None or int (Optional)
        
            If None, reset to original seed, else reset to new_seed.
            Default is None.
        """

        if not(new_seed is None):
            _checks.is_int(new_seed, "new_seed")
            self.seed = new_seed

        self.rng = np.random.default_rng(seed=self.seed)

        return