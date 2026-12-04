import numpy as np
from sklearn.base import BaseEstimator
from sklearn.neighbors import NearestNeighbors

from . import _checks

class _BaseNoise():
    """A base class to enable type checking for noise in general.
    All noise has samples of a specified size n and the attribute 
    is_state_dependent is set to False by default. All child 
    classes should provide a method named sample. The sampling 
    method should take only one argument if is_state_dependent is 
    False, namely the number of samples k. If is_state_dependent is 
    True, it should take the state(s) as a second argument.
    """

    def __init__(self, n=1):
        _checks.is_strict_pos_int(n, "n")
        self.n = n
        self.is_state_dependent = False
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
            _checks.is_vec_n(mu, self.n, "mu")
            _checks.is_cov_mat_n(cov, self.n, "cov")
            self.mu = mu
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
            _checks.is_vec_n(low, self.n, "low")
            _checks.is_vec_n(high, self.n, "high")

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

class StateDependentGaussianWhiteNoise(_BaseRngNoise):
    """Gaussian white noise process where the expected value and
    covariance depend on the state x.

    This process can be sampled to generate sequences of noise for 
    simulations. 

    ### Parameters
    - n: int
    
        Number of components of each noise sample. Each sample is a 
        a 1D array of size n.

    - mu: array or callable

        Expected value or bias of the noise either as an array 
        (if only covariance is state-dependent) or as a function of 
        the state. If as a function: should return a numerical 
        scalar or a 1D array of size n of numerical scalars. 

    - cov: callable

        Autocovariance of the noise as a function of the state. 
        Should be a strictly positive scalar for n=1 or a square, 
        positive definite matrix for n>1.

    - seed: None or int (Optional)

        Seed passed to random number generator. Default is None
    
    ### Attributes
    - rng: numpy.random.default_rng(seed=seed)

        Random number generator used to draw samples.
    """

    def __init__(self, n, mu, cov, seed=None):
        super().__init__(n=n, seed=seed)
        self.is_state_dependent = True

        # Check mu and cov
        if isinstance(mu, np.array):
            _checks.is_vec_n(mu, self.n, "mu")
        elif not (isinstance(mu, callable)):
            raise TypeError(f"mu should be an array or a callable taking the state as an argument, but is of type {type(mu)} instead.")
        dummy_input = np.zeros(self.n)
        try:
            dummy_res = mu(dummy_input)
        except:
            raise ValueError(f"mu should accept arrays of shape ({self.n},) as the only input.")
        _checks.is_vec_n(dummy_res, self.n, "The ouput of mu")

        if not (isinstance(cov, callable)):
            raise TypeError(f"cov should be a callable taking the state as an argument, but is of type {type(cov)} instead.")
        try:
            dummy_res = cov(dummy_input)
        except:
            raise ValueError(f"cov should accept arrays of shape ({self.n},) as the only input.")
        _checks.is_cov_mat_n(dummy_res, self.n, "The ouput of cov")

        return

    def sample(self, x, k=1):
        """Generate k samples of the noise process.
        
        ### Parameters
        - x: array

            State(s) for which the samples are to be drawn. Should
            be of shape (n,) if k=1, else of shape (n, k)

        - k: int (Optional)

            Amount of samples to generate. Default is 1.
        
        ### Returns
        - samples: array

            Numpy array of floats of shape (n, k).
        """

        # Check input
        _checks.is_strict_pos_int(k, "k")
        if k == 1:
            _checks.is_vec_n(x, self.n, "x")
        else:
            _checks.is_mat(x, "x")
            if x.shape != (self.n, k):
                raise ValueError(f"x should be of shape {(self.n, k)}, but is of shape {x.shape} instead.")

        # Generate noise
        if self.n == 1:
            if k == 1:
                samples = self.rng.standard_normal(size=k) * np.sqrt(self.cov(x)) + self.mu(x)
                samples = samples.reshape((1, ))
            else:
                samples = np.zeros_like(x)
                for i in np.arange(k):
                    samples[:, i] = self.rng.standard_normal(size=k) * np.sqrt(self.cov(x[:, i])) + self.mu(x[:, i])
        else:
            if k == 1:
                samples = self.rng.multivariate_normal(self.mu(x), self.cov(x), size=k)
                samples = samples.squeeze()
            else:
                samples = np.zeros_like(x)
                for i in np.arange(k):
                    samples[:, i] = self.rng.multivariate_normal(self.mu(x[:, i]), self.cov(x[:, i]), size=k).squeeze()

        return samples

class KnnErrors(BaseEstimator):
    """Provides an object to store errors made by regressors, 
    and associated methods to efficiently retrieve local means 
    and covariances of the errors. Relies on a KNN approach in 
    the space of the regression targets, using sklearn.NearestNeighbors 
    under the hood.

    ### Parameters:
    - k: int (Optional)

        The amount of neighbors to use in mean and covariance 
        calculations. Should be sufficiently high for accurate 
        results, should be higher for higher dimensions of the 
        regression targets. Default is 100.

    - reduce: bool (Optional)

        If False, the NearestNeighbors object containing the 
        errors is used to calculate the mean and covariance 
        every time get_mu or get_cov is called. 
        If True, a second, smaller NearestNeighbors object is 
        created that contains pre-computed means and covariances.
        Setting this to True significantly increases fitting time, 
        but also signififcantly reduces evaluation time of get_mu 
        and get_cov.
    """

    def __init__(self, k=100, reduce=True):
        _checks.is_strict_pos_int(k, "k")
        self.k = k

        _checks.is_bool(reduce, "reduce")
        self.reduce = reduce

        self.is_fitted_ = False

        return

    def fit(self, x, pred):
        # Input checking
        _checks.is_mat(x, "x")
        _checks.is_mat(pred, "pred")
        if x.shape != pred.shape:
            raise ValueError(f"x and pred should have the same shape, but are of shape {x.shape} and {pred.shape}, respectively.")

        # Initializing
        self.npts, self.n = x.shape
        errors = pred - x
        self.errors = errors
        self.states = x
        self.nn_states = NearestNeighbors(n_neighbors=self.k)
        self.nn_states.fit(x)
        self.is_fitted_ = True

        # Reduction
        if self.reduce:
            # Number of points in reduced NearestNeighbours object
            self.npts_reduced = np.floor(self.npts/self.k).astype(int)

            # Calculate average distance of the k nearest neighbours of each point
            distances, idxs = self.nn_states(self.states)
            avg_distance_per_sample = np.mean(distances, axis=1)
            avg_distance_global = np.mean(avg_distance_per_sample)

            # Sample npts_reduced points, likelihood of sampling a point is inversely proportional to its average distance
        else:
            pass

        return

    def predict(self, x):
        if not self.is_fitted_:
            raise RuntimeError("KnnErrors is not fitted yet. Call fit before calling predict.")

        _checks.is_mat(x, "x")
        if x.shape[1] != self.n:
            raise ValueError(f"x should have {self.n} features/columns but is of shape {x.shape} instead.")
        
        if self.reduce:
            pass
        else:
            nearest_idxs = self.nn_states.kneighbors(x.reshape((1, -1)), return_distance=False)
            nearest_errors = self.errors[nearest_idxs[0]]
            bias_local = np.mean(nearest_errors, axis=0)
            cov_local = np.cov(nearest_errors, rowvar=False)

        return bias_local, cov_local


# class Disturbance(_BaseNoise):
#     """Apply disturbances the same way you apply noise.
#     To be implemented...
#     """

#     def __init__(self, n=1):
#         # _BaseNoise
#         super().__init__(n=n)
#         return