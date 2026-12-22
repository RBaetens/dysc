from collections.abc import Callable

import numpy as np

from .BaseWhiteNoise import BaseWhiteNoise
from ..utils import checks


class StateDependentGaussianWhiteNoise(BaseWhiteNoise):
    """Gaussian white noise process where the expected value and
    covariance depend on the state x. You can initialize an instance 
    of this class in two ways: by providing a callable state-dependent 
    mu and cov, or by providing a state-dependent errors object, such 
    as a KnnErrors object.

    This process can be sampled to generate sequences of noise for 
    simulations. 

    ### Parameters
    - n: int
    
        Number of components of each noise sample. Each sample is a 
        a 1D array of size n.

    - mu: array | callable | None (Optional)

        Can be None only if state_dependent_errors is not None. 
        Expected value or bias of the noise either as an array 
        (if only covariance is state-dependent) or as a function of 
        the state. If as a function: should return a numerical 
        scalar or a 1D array of size n of numerical scalars. 
        Default is None.

    - cov: callable | None (Optional)

        Can be None only if state_dependent_errors is not None. 
        Autocovariance of the noise as a function of the state. 
        Should be a strictly positive scalar for n=1 or a square, 
        positive definite matrix for n>1.
        Default is None.
    
    - state_dependent_errors: KnnErrors | ... | None

        Can be None only if mu and cov are not None. 
        If modeling errors as noise, this way of initializing
        results in the fastest sampling. So if state_dependent_errors, 
        mu and cov are all not None, mu and cov are ignored.
        Default is None. 
    
    - bias: "ignore" | "exact" | "extra_cov" (Optional)
    
        How to handle the bias when the errors are represented 
        as noise. "ignore" sets the expected value of the noise 
        to zero and makes no further changes. "exact" sets the 
        expected value of the noise (as a function of the state). 
        "extra_cov" integrates the bias into the covariance matrix 
        by squaring it and adding it to the diagonal. Default 
        is "extra_cov".

    - seed: None or int (Optional)

        Seed passed to random number generator. Default is None
    
    ### Attributes
    - rng: numpy.random.default_rng(seed=seed)

        Random number generator used to draw samples.
    """

    def __init__(self, 
                 n: int, 
                 mu: Callable | np.ndarray, 
                 cov: Callable, 
                 seed: int | None = None):

        super().__init__(n=n, seed=seed)
        self.is_state_dependent = True

        # Check mu and cov
        if isinstance(mu, np.ndarray):
            checks.is_vec_n(mu, self.n, "mu")
            self.mu_constant = True
        elif not callable(mu):
            raise TypeError(f"mu should be an array or a callable taking the state as an argument, but is of type {type(mu)} instead.")
        else:
            dummy_input = np.zeros(self.n)
            try:
                dummy_res = mu(dummy_input)
            except:
                raise ValueError(f"mu should accept arrays of shape ({self.n},) as the only input.")
            checks.is_vec_n(dummy_res, self.n, "The ouput of mu")
            self.mu_constant = False

        if not callable(cov):
            raise TypeError(f"cov should be a callable taking the state as an argument, but is of type {type(cov)} instead.")
        try:
            dummy_input = np.zeros(self.n)
            dummy_res = cov(dummy_input)
        except:
            raise ValueError(f"cov should accept arrays of shape ({self.n},) as the only input.")
        checks.is_cov_mat_n(dummy_res, self.n, "The ouput of cov")

        self.mu = mu
        self.cov = cov

        return

    def sample(self, x: np.ndarray, k: int = 1) -> np.ndarray:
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
        checks.is_strict_pos_int(k, "k")
        if k == 1:
            checks.is_vec_n(x, self.n, "x")
        else:
            checks.is_mat(x, "x")
            if x.shape != (self.n, k):
                raise ValueError(f"x should be of shape {(self.n, k)}, but is of shape {x.shape} instead.")

        # Generate noise
        if self.n == 1:
            if k == 1:
                if self.mu_constant:
                    samples = self.rng.standard_normal() * np.sqrt(self.cov(x)) + self.mu
                else:
                    samples = self.rng.standard_normal() * np.sqrt(self.cov(x)) + self.mu(x)
                samples = samples.reshape((1, ))
            else:
                samples = np.zeros_like(x)
                if self.mu_constant:
                    for i in np.arange(k):
                        samples[:, i] = self.rng.standard_normal() * np.sqrt(self.cov(x[:, i])) + self.mu
                else:
                    for i in np.arange(k):
                        samples[:, i] = self.rng.standard_normal() * np.sqrt(self.cov(x[:, i])) + self.mu(x[:, i])
        else:
            if k == 1:
                if self.mu_constant:
                    samples = self.rng.multivariate_normal(self.mu, self.cov(x))
                else:
                    samples = self.rng.multivariate_normal(self.mu(x), self.cov(x))
                samples = samples.squeeze()
            else:
                samples = np.zeros_like(x)
                if self.mu_constant:
                    for i in np.arange(k):
                        samples[:, i] = self.rng.multivariate_normal(self.mu, self.cov(x[:, i])).squeeze()
                else:
                    for i in np.arange(k):
                        samples[:, i] = self.rng.multivariate_normal(self.mu(x[:, i]), self.cov(x[:, i])).squeeze()

        return samples

    def get_cov(self, x: np.ndarray) -> np.ndarray:
        """Get the covariance matrix for a given state.

        ### Parameters
        - x: array

            State to get the estimated covariance for.
            Should be of shape (n, ).
        
        ### Returns
        - cov: array

            (n, n) covariance matrix.
        """
        checks.is_arr_like_size(x, "x", self.n)
        return self.cov(x)

    def get_mu(self, x: np.ndarray) -> np.ndarray:
        """Get the expected value of the noise for a given state.

        ### Parameters
        - x: array

            State to get the expected value for.
            Should be of shape (n, ).
        
        ### Returns
        - mu: array

            (n, ) expected value array.
        """
        checks.is_arr_like_size(x, "x", self.n)
        return self.mu(x)
