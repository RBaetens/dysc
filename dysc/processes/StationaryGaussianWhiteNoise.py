import numpy as np

from .BaseWhiteNoise import BaseWhiteNoise
from ..utils import checks


class StationaryGaussianWhiteNoise(BaseWhiteNoise):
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
        Default is 1.

    - seed: None or int (Optional)

        Seed passed to random number generator. Default is None
    
    ### Attributes
    - rng: numpy.random.default_rng(seed=seed)

        Random number generator used to draw samples.
    """

    def __init__(self, 
                 n: int = 1, 
                 mu: np.ndarray | float | int = 0, 
                 cov: np.ndarray | float | int = 1, 
                 seed: int | None = None):
        
        # Initialize sample size and random number generator
        super().__init__(n=n, seed=seed)

        if self.n == 1:
            checks.is_num(mu, "mu")
            checks.is_strict_pos_num(cov, "cov")
            self.mu = mu
            self.cov = cov
        else:
            checks.is_vec_n(mu, self.n, "mu")
            checks.is_cov_mat_n(cov, self.n, "cov")
            self.mu = mu
            self.cov = cov

        return
    
    def sample(self, k: int = 1) -> np.ndarray:
        """Generate k samples of the noise process.

        ### Parameters
        - k: int (Optional)

            Amount of samples to generate. Default is 1.
        
        ### Returns
        - samples: array

            Numpy array of floats of shape (n, k).
        """

        # Check input
        checks.is_strict_pos_int(k, "k")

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
