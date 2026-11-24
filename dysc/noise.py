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

class _BaseRngNoise(_BaseNoise):
    """A base class for all noise processes that rely on 
    np.random.default_rng(). Provides the reset() method.
    """

    def __init__(self, n=1, seed=None):
        # _BaseNoise to assign sample array size
        super().__init__(n=n)

        # Input checking
        if not(seed is None):
            _checks.is_int(seed, "seed")
        self.seed = seed
        self.rng = np.random.default_rng(seed=seed)

        return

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

class StationaryGaussianWhiteNoise(_BaseRngNoise):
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

    def __init__(self, n=1, mu=0, cov=1, seed=None):
        # Initialize sample size and random number generator
        super().__init__(n=n, seed=seed)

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

class StationaryUniformWhiteNoise(_BaseRngNoise):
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
    
    def __init__(self, n=1, low=0, high=1, seed=None):
        # Initialize sample size and random number generator
        super().__init__(n=n, seed=seed)

        if self.n == 1:
            _checks.is_num(low, "low")
            _checks.is_strict_pos_num(high, "high")
            self.low = low
            self.high = high
        else:
            _checks.is_vec(low, "low")
            if low.size != self.n:
                raise ValueError(f"'low' should have size {self.n} but has size {low.size} instead.")

            _checks.is_vec(high, "high")
            if high.size != self.n:
                raise ValueError(f"'high' should have size {self.n} but has size {high.size} instead.")

            for i in np.arange(self.n):
                if low[i] >= high[i]:
                    raise ValueError("All elements of 'low' should be smaller than their respective counterparts in 'high'.")

            self.low = low
            self.high = high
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

class ShotNoise(_BaseRngNoise):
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

    def __init__(self, n=1, mu_base=0, cov_base=1, mu_shots=0, cov_shots=100, threshold=0.99, seed=None):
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
        _checks.is_strict_pos_num(threshold, "threshold")
        if threshold >= 1:
            raise ValueError(f"'threshold should be in the open interval (0, 1), but is {threshold} instead.")
        self.threshold = threshold
        return

    # Have to overwrite reset()
    def reset(self, new_seed=None):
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

    def sample(self, k=1): 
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

class Disturbance(_BaseNoise):
    """Apply disturbances the same way you apply noise.
    To be implemented...
    """

    def __init__(self, n=1):
        # _BaseNoise
        super().__init__(n=n)
        return