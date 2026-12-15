import numpy as np

from .BaseWhiteNoise import BaseWhiteNoise
from ..utils import checks


class StationaryUniformWhiteNoise(BaseWhiteNoise):
    """Stationary uniform white noise process. Samples are 
    drawn from a uniform distribution on [low, high).
    
    This process can be sampled to generate sequences of noise for 
    simulations. 

    ### Parameters
    - n: int (Optional)

        Number of components of each noise sample. Each sample is a 
        a 1D array of size n. Default is 1. 

    - low: scalar or array (Optional)

        Lower boundary for the interval. Should be a numerical 
        scalar or a 1D array of size n of numerical scalars. 
        Default is 0. 

    - high: scalar or array (Optional)

        Upper boundary for the interval. Should be a numerical 
        scalar or a 1D array of size n of numerical scalars. 
        Default is 1. 

    - seed: None or int (Optional)

        Seed passed to random number generator. Default is None
    
    ### Attributes
    - rng: numpy.random.default_rng(seed=seed)

        Random number generator used to draw samples.
    """
    
    def __init__(self, 
                 n: int = 1, 
                 low: np.ndarray | float | int = 0, 
                 high: np.ndarray | float | int = 1, 
                 seed: int | None = None):
        
        # Initialize sample size and random number generator
        super().__init__(n=n, seed=seed)

        if self.n == 1:
            checks.is_num(low, "low")
            checks.is_strict_pos_num(high, "high")
            self.low = low
            self.high = high
        else:
            checks.is_vec_n(low, self.n, "low")
            checks.is_vec_n(high, self.n, "high")

            for i in np.arange(self.n):
                if low[i] >= high[i]:
                    raise ValueError("All elements of 'low' should be smaller than their respective counterparts in 'high'.")

            self.low = low
            self.high = high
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
            samples = self.rng.uniform(low=self.low, high=self.high, size=k)
            if k == 1:
                samples = samples.reshape((1, ))
            else:
                samples = samples.reshape((1, -1))
        else:
            samples = np.zeros((self.n, k))
            for i in np.arange(self.n):
                samples[i, :] = self.rng.uniform(low=self.low[i], high=self.high[i], size=k)

        return samples
