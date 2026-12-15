import numpy as np

from .BaseWhiteNoise import BaseWhiteNoise
from .StationaryGaussianWhiteNoise import StationaryGaussianWhiteNoise
from .StationaryUniformWhiteNoise import StationaryUniformWhiteNoise
from ..utils import checks


class ShotNoise(BaseWhiteNoise):
    """Shot noise process constructed from two stationary
    Gaussian white noise processes and one stationary white noise 
    process with uniform distribution over [0, 1). One of the 
    Gaussian processes should have a much larger covariance, 
    but those samples are only added to the shot noise 
    whenever the samples of the uniform process cross a specified 
    threshold.
    
    This process can be sampled to generate sequences of noise for 
    simulations. 

    ### Parameters
    - n: int (Optional)

        Number of components of each noise sample. Each sample is a 
        a 1D array of size n. Default is 1. 

    - mu_base: scalar or array (Optional)

        Expected value or bias of the base noise. Should be a numerical 
        scalar or a 1D array of size n of numerical scalars. 
        Default is 0. 

    - cov_base: scalar or array (Optional)

        Autocovariance of the base noise. Should be a strictly positive 
        scalar for n=1 or a square, positive definite matrix for n>1. 
        Default is 1.

    - mu_shots: scalar or array (Optional)
    
        Expected value or bias of the peaks in the noise. Should be 
        a numerical scalar or a 1D array of size n of numerical scalars. 
        Default is 0. 

    - cov_shots: scalar or array (Optional)

        Autocovariance of the peaks in the noise. Should be a strictly positive 
        scalar for n=1 or a square, positive definite matrix for n>1. 
        Default is 100.
    
    - threshold: scalar (Optional)

        Should be a float in the interval (0, 1). Default is 0.99.
    
    - seed: None or int (Optional)

        Seed passed to random number generator. Default is None
    
    ### Attributes
    - base: StationaryGaussianWhiteNoise

    - shots: StationaryGaussianWhiteNoise

    - thresholding: StationaryUniformWhiteNoise
    """

    def __init__(self, 
                 n: int = 1, 
                 mu_base: np.ndarray | float | int = 0, 
                 cov_base: np.ndarray | float | int = 1, 
                 mu_shots: np.ndarray | float | int = 0, 
                 cov_shots: np.ndarray | float | int = 100, 
                 threshold: float = 0.99, 
                 seed: int | None = None):
        
        # _BaseRngNoise for n and seed
        super().__init__(n=n, seed=seed)

        # Initialize other processes
        if not(seed is None):
            self.base = StationaryGaussianWhiteNoise(n=n, mu=mu_base, cov=cov_base, seed=seed)
            self.shots = StationaryGaussianWhiteNoise(n=n, mu=mu_shots, cov=cov_shots, seed=seed+1)
            self.thresholding = StationaryUniformWhiteNoise(n=1, low=0, high=1, seed=seed+2)
        else:
            self.base = StationaryGaussianWhiteNoise(n=n, mu=mu_base, cov=cov_base)
            self.shots = StationaryGaussianWhiteNoise(n=n, mu=mu_shots, cov=cov_shots)
            self.thresholding = StationaryUniformWhiteNoise(n=1, low=0, high=1)

        # Threshold
        checks.is_strict_pos_num(threshold, "threshold")
        if threshold >= 1:
            raise ValueError(f"'threshold should be in the open interval (0, 1), but is {threshold} instead.")
        self.threshold = threshold
        return

    # Have to overwrite reset()
    def reset(self, new_seed: int | None = None):
        """Reset the random number generator.

        ### Parameters
        - new_seed: None or int (Optional)
        
            If None, reset to original seed, else reset to new_seed.
            Default is None.
        """

        self.base.reset(new_seed=new_seed)
        self.shots.reset(new_seed=new_seed)
        self.thresholding.reset(new_seed=new_seed)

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

        samples_base = self.base.sample(k=k)
        samples_shots = self.shots.sample(k=k)
        samples_thresholding = self.thresholding.sample(k=k)

        if (self.n > 1) and (k > 1):
            mask = np.tile((samples_thresholding > self.threshold), (self.n, 1))
        else:
            mask = (samples_thresholding > self.threshold)

        samples = samples_base + mask*samples_shots

        return samples
