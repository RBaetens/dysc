import numpy as np

from ..utils import checks


class BaseKalmanFilter():
    """Base class for all Kalman filters. Every Kalman
    filter has an estimate for the state with an 
    associated error covariance. 
    
    !!! Child classes: call super().__init__() after 
    system-related attributes (e.g. self.n, self.input_allowed, ...) 
    have been set. !!!

    !!! Child classes: should provide a _predict() and a 
    _update() method that implement the predict and update 
    step of the Kalman filter for one iteration. This class 
    provides wrappers predict(), update() and predict_update() 
    that handle checks and multiple iterations. !!!

    ### Parameters
    - xhat0: None or array (Optional)

        Initial estimate for the state.

    - P0: None or array (Optional)

        Initial estimate for the error covariance.
    
    - periodic_variables: None or dict (Optional)

        If not None, the filter assumes some variables are 
        periodic. The dictionary should have indices of the 
        state as keys, specifying which variables are periodic. 
        The values are the interval (array_like of size 2) 
        specifying the domain to which the variables are 
        constrained. Default is None.
        
    ### Attributes
    - xhat: None or array

        Current estimate of the state.

    - P: None or array

        Current estimate of the error covariance.
    """

    def __init__(self, 
                 xhat0: np.ndarray | None = None, 
                 P0: np.ndarray | None = None, 
                 periodic_variables: dict | None =None):
        
        if xhat0 is None:
            self.xhat = None
            self.xhat0 = None
            self.xhat_defined = False
        else:
            checks.is_vec_n(xhat0, self.n, "xhat0")
            self.xhat = xhat0
            self.xhat0 = xhat0
            self.xhat_defined = True

        if P0 is None:
            self.P = None
            self.P0 = None
            self.P_defined = False
        else:
            checks.is_cov_mat_n(P0, self.n, "P0")
            self.P = P0
            self.P0 = P0
            self.P_defined = True

        if periodic_variables is None:
            self._low = None
            self._high = None
            self.is_periodic = False
        else:
            self._low = np.ones(self.n)*(-np.inf)
            self._high = np.ones(self.n)*(np.inf)
            self.is_periodic = True
            
            if not isinstance(periodic_variables, dict):
                raise TypeError(f"periodic_variables should be of type dict, but is of type {type(periodic_variables)} instead.")

            for key in periodic_variables.keys():
                checks.is_pos_int(key, "The keys of periodic_variables")
                if key >= self.n:
                    raise TypeError(f"The keys of periodic_variables should be indices for the state array, but found {key} among them.")
                val = periodic_variables[key]
                checks.is_arr_like_size(val, "The values of periodic_variables", 2)
                checks.is_num(val[0], "The boundaries of the intervals in periodic_variables")
                checks.is_num(val[1], "The boundaries of the intervals in periodic_variables")
                if val[0] >= val[1]:
                    raise ValueError(f"The right sides of the boundaries should be greater than the left sides, but found {val}.")

                self._low[key] = val[0]
                self._high[key] = val[1]
            
        return

    def reset(self):
        """Reset the Kalman filter. This resets the estimate for the 
        state and the associated error covariance to its initial  
        values.
        """

        self.xhat = self.xhat0
        self.P = self.P0

        return

    def get_xhat(self) -> np.ndarray:
        """Getter for the current estimate of the state.

        ### Returns:
        - xhat: array

            Current estimate of the state.
        """
        return self.xhat
    
    def set_xhat0(self, xhat0: np.ndarray):
        """Set a value for the initial estimate of the state. 
        This also resets the xhat to this value.

        ### Parameters:
        - xhat0: array

            Initial estimate of the state before any observations.
        """

        if xhat0 is None:
            self.xhat = None
            self.xhat0 = None
            self.xhat_defined = False
        else:
            checks.is_vec_n(xhat0, self.n, "xhat0")
            self.xhat = xhat0
            self.xhat0 = xhat0
            self.xhat_defined = True

        return

    def get_P(self) -> np.ndarray:
        """Getter for the current estimated error covariance matrix.
        
        ### Returns:
        - P: array
        
            Current estimate of the error covariance matrix."""
        return self.P
    
    def set_P0(self, P0: np.ndarray):
        """Set a value for the initial estimate of the error covariance. 
        This also resets the P to this value.

        ### Parameters:
        - P0: array

            Initial estimate of the error covariance matrix before 
            any observations.
        """

        if P0 is None:
            self.P = None
            self.P0 = None
            self.P_defined = False
        else:
            checks.is_vec_n(P0, self.n, "P0")
            self.P = P0
            self.P0 = P0
            self.P_defined = True
            
        return

    def _check_filter(self, z, u, method) -> tuple[int, int, bool]:
        """Does all the checks required before calling predict(), 
        update() or predict_update().

        ### Parameters:
        - z: None | array

            The observations. None or of shape (p, ) or (p, n_obs).

        - u: None | array

            The inputs. None or of shape (m, ) or (m, n_obs).

        - method: "predict" | "update" | "predict_update"

            Which method the check is for. For update(), only 
            shape (m, ) is allowed for u. For predict(), z must 
            be None.

        ### Returns
        - n_obs: int

            Amount of observations.

        - n_inp: int

            Amount of inputs.

        - with_input: bool

            Whether the input should be taken into account.
        """

        # Check if filter is initialized
        if not(self.P_defined):
            raise RuntimeError("Tried to update filter but error covariance P is not defined. You can set this using set_P0() or during initialization of the filter.")
        if not(self.xhat_defined):
            raise RuntimeError("Tried to update filter but state estimate xhat is not defined. You can set this using set_xhat0() or during initialization of the filter.")
        
        # z
        if method == "predict":
            if not (z is None):
                raise TypeError(f"z should be None for the predict() method.")
            n_obs = 0
        elif (method == "update") or (method == "predict_update"):
            if isinstance(z, np.ndarray):
                if z.ndim == 1:
                    checks.is_vec_n(z, self.p, "z")
                    n_obs = 1
                elif z.ndim == 2:
                    checks.is_mat(z, "z")
                    n_obs = z.shape[1]
                    if z.shape[0] != self.p:
                        raise ValueError(f"z should have size {self.p} along axis 0, but is of shape {z.shape} instead.")
                else:
                    raise ValueError(f"z should be of shape ({self.p}, ) or ({self.p}, n_obs) but is of shape {z.shape} instead.")
            else:
                raise TypeError(f"z should be of type numpy.ndarray, but is type {type(z)} instead.")
        else:
            raise ValueError(f"method should be 'predict', 'update' or 'predict_update', but is {method} instead.")

        # u
        if method == "update":
            if u is None:
                n_inp = 0
                with_input = False
            elif not(self.input_allowed):
                raise RuntimeError("The filter does not accept input.")
            
            checks.is_vec_n(u, self.m, "u")
            n_inp = 1
            with_input = True

        else:
            if u is None:
                n_inp = 0
                with_input = False
            elif not(self.input_allowed):
                raise RuntimeError("The filter does not accept input.")
            elif isinstance(u, np.ndarray):
                if u.ndim == 1:
                    checks.is_vec_n(u, self.m, "u")
                    n_inp = 1
                elif u.ndim == 2:
                    checks.is_mat(u, "u")
                    n_inp = u.shape[1]
                    if u.shape[0] != self.m:
                        raise ValueError(f"u should have size {self.m} along axis 0, but is of shape {u.shape} instead.")
                else:
                    raise ValueError(f"u should be of shape ({self.m}, ) or ({self.m}, n_obs) but is of shape {u.shape} instead.")
                
                if (n_inp != n_obs) and (method != "predict"):
                    raise ValueError(f"z, and u should have the same size along axis 1, or both be 1-dimensional, but are of shapes {z.shape} and {u.shape} respectively.")
                
                with_input = True
            else:
                raise TypeError(f"u should be None, or of type numpy.ndarray, but is type {type(u)} instead.")
        
        return n_obs, n_inp, with_input

    def predict(self, u: np.ndarray | None = None, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Propagate the filter forward in time for one or 
        more steps. Propagating for multiple steps can be useful 
        when no new observations are available. 
        
        ### Parameters
        - u: None | array (Optional)

            Inputs to use for every step. Should be None 
            or of shape (m, ) or (m, n_inp). Default is None.

        - k: int (Optional)

            Amount of steps if u is not given. Default is 1.

        ### Returns
        - res: tuple

            (xhat, P), sequence of estimated states and corresponding 
            error covariance matrix estimates. Of shapes (n, n_inp) and 
            (n, n, n_inp), or (n, k) and (n, n, k).
        """

        # Run checks
        _, n_inp, with_input = self._check_filter(None, u, "predict")
        checks.is_strict_pos_int(k, "k")
        if not with_input:
            n_inp = k

        # Predict
        if n_inp == 1:
            xhat, P = self._predict(u, with_input)
        else:
            xhat = np.zeros((self.n, n_inp))
            P = np.zeros((self.n, self.n, n_inp))
            if with_input:
                for i in np.arange(n_inp):
                    xhat[:, i], P[:, :, i] = self._predict(u[:, i], with_input)
            else:
                for i in np.arange(n_inp):
                    xhat[:, i], P[:, :, i] = self._predict(u, with_input)
        
        return (xhat, P)

    def update(self, z: np.ndarray, u: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Update the filter using 1 observation or a sequence of 
        observations. Be careful: this does not propagate the filter 
        forward in time! A sequence would mean multiple independent 
        observations at the same time step which can rarely be used. 
        Use predict_update() to handle a sequence of observations at 
        different times. Updates xhat and P.
        
        ### Parameters
        - z: array

            The observation(s) at one time. Should be of shape (p, n_obs), 
            with n_obs the amount of observations.
        
        - u: None or array (Optional)

            The corresponding input, if applicable. Should be of 
            shape (m, ). Default is None. 
        
        ### Returns
        - res: tuple

            (xhat, P), sequence of estimated states and corresponding 
            error covariance matrix estimates. Of shapes (n, n_obs) and 
            (n, n, n_obs).
        """

        # Run checks
        n_obs, _, with_input = self._check_filter(z, u, "update")

        # Update
        if n_obs == 1:
            xhat, P = self._update(z, u, with_input)
        else:
            xhat = np.zeros((self.n, n_obs))
            P = np.zeros((self.n, self.n, n_obs))
            for i in np.arange(n_obs):
                xhat[:, i], P[:, :, i] = self._update(z[:, i], u, with_input)
        
        return (xhat, P)

    def predict_update(self, z: np.ndarray, u: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Executes full iterations of the Kalman filter, first the 
        predict step, then the update step. Repeated if z is an array 
        of multiple observations. This function is what you need 
        99% of the time when you want to use a Kalman filter.
        
        ### Parameters
        - z: array

            The observation(s). Should be of shape (p, ) or (p, n_obs), 
            with n_obs the amount of observations.
        
        - u: None or array (Optional)

            The corresponding input, if applicable. Should be of 
            shape (m, ) or (m, n_obs). Default is None. 
        
        ### Returns
        - res: tuple

            (xhat, P), sequence of estimated states and corresponding 
            error covariance matrix estimates. Of shapes (n, n_obs) and 
            (n, n, n_obs).
        """

        # Run checks
        n_obs, _, with_input = self._check_filter(z, u, "predict_update")

        # Update
        if n_obs == 1:
            _ = self._predict(u, with_input)
            xhat, P = self._update(z, u, with_input)
        else:
            xhat = np.zeros((self.n, n_obs))
            P = np.zeros((self.n, self.n, n_obs))
            if with_input:
                for i in np.arange(n_obs):
                    _ = self._predict(u[:, i], with_input)
                    xhat[:, i], P[:, :, i] = self._update(z[:, i], u[:, i], with_input)
            else:
                for i in np.arange(n_obs):
                    _ = self._predict(u, with_input)
                    xhat[:, i], P[:, :, i] = self._update(z[:, i], u, with_input)
        
        return (xhat, P)
