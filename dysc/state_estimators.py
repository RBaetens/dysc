import numpy as np
from scipy.integrate import solve_ivp

from . import _checks
from .dynamical_systems import _BaseLinearSystem, DiscreteLinearSystem, ContinuousLinearSystem, _BaseNonlinearSystem, DiscreteNonlinearSystem, ContinuousNonlinearSystem


####################
# HELPER FUNCTIONS #
####################

def _truncate_state(x, low, high):
    """To handle periodic variables in the state.
    Will not work if multiple periods are crossed in 
    one iteration.
    """

    period = high-low
    x = np.where(x < low, x + period, x)
    x = np.where(x > high, x - period, x)

    return x

def _untruncate_observation(z, x, low, high):
    """To handle observations of periodic variables 
    in the state. Will not work if multiple periods 
    are crossed in one iteration.
    """

    period = high-low
    diff = z-x
    z = np.where(diff > 0.5*period, z - period, z)
    z = np.where(diff < -0.5*period, z + period, z)

    return z


###############################
# MOST FUNDAMENTAL BASE CLASS #
###############################

class _BaseKalmanFilter():
    """Base class for all Kalman filters. Every Kalman
    filter has an estimate for the state with an 
    associated error covariance. 
    
    !!! Child classes: call super().__init__() after 
    system-related attributes (e.g. self.n, self.input_allowed, ...) 
    have been set. !!!

    !!! Child classes: should provide a _predict() and a 
    _update() method that implement the predict and update 
    step of the Kalman filter for one iteration. !!!
    """

    def __init__(self, xhat0=None, P0=None, periodic_variables=None):
        if xhat0 is None:
            self.xhat = None
            self.xhat0 = None
            self.xhat_defined = False
        else:
            _checks.is_vec_n(xhat0, self.n, "xhat0")
            self.xhat = xhat0
            self.xhat0 = xhat0
            self.xhat_defined = True

        if P0 is None:
            self.P = None
            self.P0 = None
            self.P_defined = False
        else:
            _checks.is_cov_mat_n(P0, self.n, "P0")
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
                _checks.is_pos_int(key, "The keys of periodic_variables")
                if key >= self.n:
                    raise TypeError(f"The keys of periodic_variables should be indices for the state array, but found {key} among them.")
                val = periodic_variables[key]
                _checks.is_arr_like_size(val, "The values of periodic_variables", 2)
                _checks.is_num(val[0], "The boundaries of the intervals in periodic_variables")
                _checks.is_num(val[1], "The boundaries of the intervals in periodic_variables")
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

    def get_xhat(self):
        """Getter for the current estimate of the state.

        ### Returns:
        xhat: array

            Current estimate of the state.
        """
        return self.xhat
    
    def set_xhat0(self, xhat0):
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
            _checks.is_vec_n(xhat0, self.n, "xhat0")
            self.xhat = xhat0
            self.xhat0 = xhat0
            self.xhat_defined = True

        return

    def get_P(self):
        """Getter for the current estimated error covariance matrix.
        
        ### Returns:
        - P: array
        
            Current estimate of the error covariance matrix."""
        return self.P
    
    def set_P0(self, P0):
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
            _checks.is_vec_n(P0, self.n, "P0")
            self.P = P0
            self.P0 = P0
            self.P_defined = True
            
        return

    def _check_filter(self, z, u, method):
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
                    _checks.is_vec_n(z, self.p, "z")
                    n_obs = 1
                elif z.ndim == 2:
                    _checks.is_mat(z, "z")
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
            
            _checks.is_vec_n(u, self.m, "u")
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
                    _checks.is_vec_n(u, self.m, "u")
                    n_inp = 1
                elif u.ndim == 2:
                    _checks.is_mat(u, "u")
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

    def predict(self, u=None, k=1):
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
        _checks.is_strict_pos_int(k, "k")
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

    def update(self, z, u=None):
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

    def predict_update(self, z, u=None):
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

##################
# LINEAR SYSTEMS #
##################

class _BaseRegularKalmanFilter(_BaseKalmanFilter):
    """Base class for regular (linear) Kalman filters. 
    The discrete and continuous filter share the same 
    update equations and most of the __init__() function. 
    """

    def __init__(self, system, xhat0=None, P0=None, periodic_variables=None):
        # Check system and assign derived attributes
        if not isinstance(system, _BaseLinearSystem):
            raise TypeError(f"'system' should be a linear system, but is of type {type(system)} instead.")
        if not system.output_allowed:
            raise ValueError(f"'system' does not generate output/measurements (z), only states (x).")
        if not (system.process_noise or system.observation_noise):
            raise ValueError(f"'system' does not contain any noise processes.")

        self.F, self.B, self.w, self.H, self.D, self.v = system.F, system.B, system.w, system.H, system.D, system.v
        self.n, self.m, self.p = system.n, system.m, system.p
        self.process_noise, self.observation_noise = system.process_noise, system.observation_noise
        self.input_allowed, self.D_defined = system.input_allowed, system.D_defined
        self.system_string = str(system)

        # Get noise covariances
        if self.process_noise:
            if self.w.is_state_dependent:
                self.Q = self.w.get_cov
            else:
                if hasattr(self.w, "cov"):
                    self.Q = self.w.cov
                else:
                    samples = self.w.sample(k=10000)
                    self.Q = np.cov(samples)
        else:
            self.Q = None

        if self.observation_noise:
            if self.v.is_state_dependent:
                self.R = self.v.get_cov
            else:
                if hasattr(self.v, "cov"):
                    self.R = self.v.cov
                else:
                    samples = self.v.sample(k=10000)
                    self.R = np.cov(samples)
        else:
            self.R = None

        # Initial estimates
        super().__init__(xhat0=xhat0, P0=P0, periodic_variables=periodic_variables)

        return

    def _update(self, z, u, with_input):
        """Performs one update iteration. See predict_update() or 
        update() for more info.
        """

        # Update P and K
        if self.observation_noise:
            if self.v.is_state_dependent:
                R = self.R(self.xhat)
                K = self.P @ self.H.transpose() @ np.linalg.inv(self.H @ self.P @ self.H.transpose() + R)
                A = np.eye(self.n) - K @ self.H
                self.P = A @ self.P @ A.transpose() + K @ R @ K.transpose()
            else:
                K = self.P @ self.H.transpose() @ np.linalg.inv(self.H @ self.P @ self.H.transpose() + self.R)
                A = np.eye(self.n) - K @ self.H
                self.P = A @ self.P @ A.transpose() + K @ self.R @ K.transpose()
        else:
            K = self.P @ self.H.transpose() @ np.linalg.inv(self.H @ self.P @ self.H.transpose())
            A = np.eye(self.n) - K @ self.H
            self.P = A @ self.P @ A.transpose()

        # 'Untruncate' the observation
        if self.is_periodic:
            z = _untruncate_observation(z, self.xhat, self._low, self._high)

        # Update state estimate
        if with_input and self.D_defined:
            self.xhat = (self.xhat.reshape((-1, 1)) + K @ (z.reshape((-1, 1)) - self.H @ self.xhat.reshape((-1, 1)) - self.D @ u.reshape((-1, 1)))).flatten()
        else:
            self.xhat = (self.xhat.reshape((-1, 1)) + K @ (z.reshape((-1, 1)) - self.H @ self.xhat.reshape((-1, 1)))).flatten()

        # Truncate state
        if self.is_periodic:
            self.xhat = _truncate_state(self.xhat, self._low, self._high)

        return (self.xhat, self.P)

class DiscreteRegularKalmanFilter(_BaseRegularKalmanFilter):
    """Implementation of a Kalman filter for dynamical systems 
    obeying the following equations: 

        x_k = F x_k-1 + B u_k-1 + w_k-1
        z_k = H x_k + D u_k + v_k
    
    ### Parameters
    - system: DiscreteLinearSystem

        System for which the Kalman filter is built.
    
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

    def __str__(self):
        return "DiscreteRegularKalmanFilter for the system below.\n" + self.system_string

    def _predict(self, u, with_input):
        """Performs one predict iteration. See predict_update() or 
        predict() for more info.
        """

        if with_input:
            self.xhat = (self.F @ self.xhat.reshape((-1, 1)) + self.B @ u.reshape((-1, 1))).flatten()
        else:
            self.xhat = (self.F @ self.xhat.reshape((-1, 1))).flatten()

        if self.process_noise:
            if self.w.is_state_dependent:
                self.P = self.F @ self.P @ self.F.transpose() + self.Q(self.xhat)
            else:
                self.P = self.F @ self.P @ self.F.transpose() + self.Q
        else:
            self.P = self.F @ self.P @ self.F.transpose()

        return (self.xhat, self.P)

class ContinuousRegularKalmanFilter(_BaseRegularKalmanFilter):
    """Implementation of a Kalman filter for dynamical systems 
    obeying the following equations: 

        x' = F x(t) + B u(t) + w(t)
        z(t) = H x(t) + D u(t) + v(t)
    
    ### Parameters
    - system: DiscreteLinearSystem

        System for which the Kalman filter is built.

    - dt: float

        Sampling time for which the filter is constructed.
    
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
    
    - num: int (Optional)

        Amount of points to evaluate the solution of 
        scipy.solve_ivp() for. Higher increases precision 
        and computation time. Default is 10.
    
    ### Attributes
    - xhat: None or array

        Current estimate of the state.

    - P: None or array

        Current estimate of the error covariance.
    """

    def __init__(self, system, dt, xhat0=None, P0=None, periodic_variables=None, num=10):
        super().__init__(system, xhat0=xhat0, P0=P0, periodic_variables=periodic_variables)

        _checks.is_strict_pos_int(num, "num")
        self.num = num
        _checks.is_strict_pos_num(dt, "dt")
        self.dt = dt
        self.t_eval = np.linspace(0, dt, num=num)

        return

    def __str__(self):
        return "ContinuousRegularKalmanFilter for the system below.\n" + self.system_string

    def _predict(self, u, with_input):
        """Performs one predict iteration. See predict_update() or 
        predict() for more info.
        """
        
        # xhat
        if with_input:
            def f_ivp(t, x):
                return (self.F @ x.reshape((-1, 1)) + self.B @ u.reshape((-1, 1))).flatten()
        else:
            def f_ivp(t, x):
                return (self.F @ x.reshape((-1, 1))).flatten()
            
        ivp_res = solve_ivp(f_ivp, (0, self.dt), self.xhat, t_eval=self.t_eval)

        if ivp_res.status == 0:
            x = ivp_res.y
        else:
            raise RuntimeError("scipy.integrate.solve_ivp failed during predict step for x")
        self.xhat = x[:, -1]

        # P
        if self.process_noise:
            if self.w.is_state_dependent:
                def P_ivp(t, P):
                    xt = x[:, np.argmax(self.t_eval >= t)]
                    Qt = self.Q(xt)
                    res = (self.F @ P.reshape((self.n, self.n))) + (P.reshape((self.n, self.n)) @ self.F.transpose()) + Qt
                    return res.flatten()
            else:
                def P_ivp(t, P):
                    res = (self.F @ P.reshape((self.n, self.n))) + (P.reshape((self.n, self.n)) @ self.F.transpose()) + self.Q
                    return res.flatten()
        else:
            def P_ivp(t, P):
                res = self.F @ P.reshape((self.n, self.n)) + P.reshape((self.n, self.n)) @ self.F.transpose()
                return res.flatten()
        
        ivp_res = solve_ivp(P_ivp, (0, self.dt), self.P.flatten(), t_eval=self.t_eval)

        if ivp_res.status == 0:
            P = ivp_res.y
        else:
            raise RuntimeError("scipy.integrate.solve_ivp failed during predict step for P")
        self.P = P[:, -1].reshape((self.n, self.n))

        return (self.xhat, self.P)


#####################
# NONLINEAR SYSTEMS #
#####################

# class ExtendedKalmanFilter():
#     def __init__(self, f, F, W, n, V, p, dt, x=None, P=None, num=10):
#         self.f = f
#         self.F = F
#         self.W = W
#         self.n = n
#         self.V = V
#         self.p = p
#         self.dt = dt
#         self.time_arr = np.linspace(0, self.dt, num=num, endpoint=True)
#         if not(x is None):
#             self.x = x
#             self.P = P
#             self.ready = True
#         else:
#             self.x = None
#             self.P = None
#             self.ready = False
#         return
    
#     def set_state(self, x):
#         self.x = x
#         return
    
#     def get_state(self):
#         return self.x

#     def set_P(self, P):
#         self.P = P
#         return
    
#     def get_P(self):
#         return self.P
    
#     def update(self, z):
#         if self.ready:
#             # Predict step
#             def f_ivp(t, x):
#                 return self.f(x)
#             ivp_res = solve_ivp(f_ivp, (0, self.dt), self.x, t_eval=self.time_arr)
#             if ivp_res.status == 0:
#                 x = ivp_res.y
#             else:
#                 raise RuntimeError("scipy.integrate.solve_ivp failed during update step for x")
#             x_pred = x[:, -1]
            
#             def P_ivp(t, P):
#                 xt = x[:, np.argmax(self.time_arr >= t)]
#                 Ft = self.F(xt)
#                 res = (Ft @ P.reshape((self.n, self.n))) + (P.reshape((self.n, self.n)) @ Ft.transpose()) + self.W
#                 return res.flatten()
#             ivp_res = solve_ivp(P_ivp, (0, self.dt), self.P.flatten(), t_eval=self.time_arr)
#             if ivp_res.status == 0:
#                 P = ivp_res.y
#             else:
#                 raise RuntimeError("scipy.integrate.solve_ivp failed during update step for P")
#             P_pred = P[:, -1].reshape((self.n, self.n))

#             # Update step
#             K = P_pred @ np.linalg.inv(P_pred + self.V)
#             x_upd = x_pred + (K @ (z - x_pred).reshape((-1, 1))).flatten()
#             P_upd = (np.eye(self.n) - K) @ P_pred

#             self.x = x_upd
#             self.P = P_upd

#         else:
#             self.x = z
#             self.P = self.V
#             self.ready = True
            
#         return
    
#     def filter_arr(self, z_arr):
#         state_arr = np.zeros(z_arr.shape)
#         for i in np.arange(z_arr.shape[0]):
#             self.update(z_arr[i])
#             state_arr[i] = self.get_state().flatten()
#         return state_arr

# class RelaxedExtendedKalmanFilter():
#     def __init__(self, f, F, W, n, V, p, dt, x=None, P=None, num=10):
#         self.f = f
#         self.F = F
#         self.W = W
#         self.n = n
#         self.V = V
#         self.p = p
#         self.dt = dt
#         self.time_arr = np.linspace(0, self.dt, num=num, endpoint=True)
#         if not(x is None):
#             self.x = x
#             self.P = P
#             self.ready = True
#         else:
#             self.x = None
#             self.P = None
#             self.ready = False
#         return
    
#     def set_state(self, x):
#         self.x = x
#         return
    
#     def get_state(self):
#         return self.x

#     def set_P(self, P):
#         self.P = P
#         return
    
#     def get_P(self):
#         return self.P
    
#     def update(self, z):
#         if self.ready:
#             # Predict step
#             def f_ivp(t, x):
#                 return self.f(x)
#             ivp_res = solve_ivp(f_ivp, (0, self.dt), self.x, t_eval=self.time_arr)
#             if ivp_res.status == 0:
#                 x = ivp_res.y
#             else:
#                 raise RuntimeError("scipy.integrate.solve_ivp failed during update step for x")
#             x_pred = x[:, -1]
            
#             def P_ivp(t, P):
#                 xt = x[:, np.argmax(self.time_arr >= t)]
#                 Ft = self.F(xt)
#                 res = (Ft @ P.reshape((self.n, self.n))) + (P.reshape((self.n, self.n)) @ Ft.transpose()) + self.W(xt)
#                 return res.flatten()
#             ivp_res = solve_ivp(P_ivp, (0, self.dt), self.P.flatten(), t_eval=self.time_arr)
#             if ivp_res.status == 0:
#                 P = ivp_res.y
#             else:
#                 raise RuntimeError("scipy.integrate.solve_ivp failed during update step for P")
#             P_pred = P[:, -1].reshape((self.n, self.n))

#             # Update step
#             K = P_pred @ np.linalg.inv(P_pred + self.V(x_pred))
#             x_upd = x_pred + (K @ (z - x_pred).reshape((-1, 1))).flatten()
#             P_upd = (np.eye(self.n) - K) @ P_pred

#             self.x = x_upd
#             self.P = P_upd

#         else:
#             self.x = z
#             self.P = self.V(z)
#             self.ready = True
            
#         return
    
#     def filter_arr(self, z_arr):
#         state_arr = np.zeros(z_arr.shape)
#         for i in np.arange(z_arr.shape[0]):
#             self.update(z_arr[i])
#             state_arr[i] = self.get_state().flatten()
#         return state_arr