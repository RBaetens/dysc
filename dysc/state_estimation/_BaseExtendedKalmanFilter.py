from collections.abc import Callable

import numpy as np
from scipy.differentiate import jacobian

from ._utils import _truncate_state
from ._utils import _untruncate_observation
from .BaseKalmanFilter import BaseKalmanFilter
from ..systems import _BaseNonlinearSystem


class _BaseExtendedKalmanFilter(BaseKalmanFilter):
    """Base class for extended Kalman filters. 
    The discrete and continuous filter share the same 
    update equations and most of the __init__() function. 
    """

    def __init__(self, 
                 system: _BaseNonlinearSystem, 
                 F: Callable | None = None, 
                 H: Callable | None = None, 
                 xhat0: np.ndarray | None = None, 
                 P0: np.ndarray | None = None, 
                 periodic_variables: dict | None = None):
        
        # Check system and assign derived attributes
        if not isinstance(system, _BaseNonlinearSystem):
            raise TypeError(f"'system' should be a linear system, but is of type {type(system)} instead.")
        if not system.output_allowed:
            raise ValueError(f"'system' does not generate output/measurements (z), only states (x).")
        if not (system.process_noise or system.observation_noise):
            raise ValueError(f"'system' does not contain any noise processes.")

        self.f, self.w, self.h, self.v = system.f, system.w, system.h, system.v
        self.n, self.m, self.p = system.n, system.m, system.p
        self.process_noise, self.observation_noise = system.process_noise, system.observation_noise
        self.input_allowed, self.h_input_allowed = system.input_allowed, system.h_input_allowed
        self.system_string = str(system)

        ### F
        # F not known as a function of the state (and input) so calculate numerically every iteration, slow!!!
        if F is None:
            if self.input_allowed:
                def F_func(x, u):
                    func = lambda y: self.f(y, u)
                    return jacobian(func, x).df
            else:
                def F_func(x):
                    return jacobian(self.f, x).df
            self.F = F_func

        # F is known: check shape of input and output
        else:
            if not callable(F):
                raise TypeError(f"F should be callable but is of type {type(F)} instead.")
            F_argcount = F.__code__.co_argcount

            if self.input_allowed:
                if F_argcount != 2:
                    raise ValueError(f"F should take two arguments, x and u, but takes {F_argcount} arguments instead.")
                dummy_state = np.zeros(self.n)
                dummy_input = np.zeros(self.m)
                try:
                    dummy_result = F(dummy_state, dummy_input)
                except:
                    raise RuntimeError(f"F should take arrays of shape ({self.n}, ) and ({self.m}, ) as its first and second argument.")
            
            else:
                if F_argcount != 1:
                    raise ValueError(f"F should take one arguments, x, but takes {F_argcount} arguments instead.")
                dummy_state = np.zeros(self.n)
                try:
                    dummy_result = F(dummy_state)
                except:
                    raise RuntimeError(f"F should take an array of shape ({self.n}, ) as its only argument.")
                
            if not isinstance(dummy_result, np.ndarray):
                raise ValueError(f"F should return a numpy array, but returns type {type(dummy_result)} instead.")
            if dummy_result.shape != (self.n, self.n):
                raise ValueError(f"F should return arrays of shape ({self.n}, {self.n}) but returns shape {dummy_result.shape} instead.")
            
            self.F = F

        ### H
        # H not known as a function of the state (and input) so calculate numerically every iteration, slow!!!
        if H is None:
            if self.h_input_allowed:
                def H_func(x, u):
                    func = lambda y: self.h(y, u)
                    return jacobian(func, x).df
            else:
                def H_func(x):
                    return jacobian(self.h, x).df
            self.H = H_func

        # H is known: check shape of input and output
        else:
            if not callable(H):
                raise TypeError(f"H should be callable but is of type {type(H)} instead.")
            H_argcount = H.__code__.co_argcount

            if self.h_input_allowed:
                if H_argcount != 2:
                    raise ValueError(f"H should take two arguments, x and u, but takes {H_argcount} arguments instead.")
                dummy_state = np.zeros(self.n)
                dummy_input = np.zeros(self.m)
                try:
                    dummy_result = H(dummy_state, dummy_input)
                except:
                    raise RuntimeError(f"H should take arrays of shape ({self.n}, ) and ({self.m}, ) as its first and second argument.")
            
            else:
                if H_argcount != 1:
                    raise ValueError(f"H should take one arguments, x, but takes {H_argcount} arguments instead.")
                dummy_state = np.zeros(self.n)
                try:
                    dummy_result = H(dummy_state)
                except:
                    raise RuntimeError(f"H should take an array of shape ({self.n}, ) as its only argument.")
                
            if not isinstance(dummy_result, np.ndarray):
                raise ValueError(f"H should return a numpy array, but returns type {type(dummy_result)} instead.")
            if dummy_result.shape != (self.p, self.n):
                raise ValueError(f"H should return arrays of shape ({self.p}, {self.n}) but returns shape {dummy_result.shape} instead.")
            
            self.H = H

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

    def _update(self, z: np.ndarray, u: np.ndarray | None, with_input: bool) -> tuple[np.ndarray, np.ndarray]:
        """Performs one update iteration. See predict_update() or 
        update() for more info.
        """

        # Get the right H
        if self.h_input_allowed and with_input:
            H = self.H(self.xhat, u)
        elif self.h_input_allowed:
            H = self.H(self.xhat, np.zeros(self.m))
        else:
            H = self.H(self.xhat)

        # Update P and K
        if self.observation_noise:
            if self.v.is_state_dependent:
                R = self.R(self.xhat)
                K = self.P @ H.transpose() @ np.linalg.inv(H @ self.P @ H.transpose() + R)
                A = np.eye(self.n) - K @ H
                self.P = A @ self.P @ A.transpose() + K @ R @ K.transpose()
            else:
                K = self.P @ H.transpose() @ np.linalg.inv(H @ self.P @ H.transpose() + self.R)
                A = np.eye(self.n) - K @ H
                self.P = A @ self.P @ A.transpose() + K @ self.R @ K.transpose()
        else:
            K = self.P @ H.transpose() @ np.linalg.inv(H @ self.P @ H.transpose())
            A = np.eye(self.n) - K @ H
            self.P = A @ self.P @ A.transpose()

        # 'Untruncate' the observation
        if self.is_periodic:
            z = _untruncate_observation(z, self.xhat, self._low, self._high)

        # Update state estimate
        if with_input and self.h_input_allowed:
            self.xhat = (self.xhat.reshape((-1, 1)) + K @ (z.reshape((-1, 1)) - self.h(self.xhat, u).reshape((-1, 1)))).flatten()
        elif self.h_input_allowed:
            self.xhat = (self.xhat.reshape((-1, 1)) + K @ (z.reshape((-1, 1)) - self.h(self.xhat, np.zeros(self.m)).reshape((-1, 1)))).flatten()
        else:
            self.xhat = (self.xhat.reshape((-1, 1)) + K @ (z.reshape((-1, 1)) - self.h(self.xhat).reshape((-1, 1)))).flatten()

        # Truncate state
        if self.is_periodic:
            self.xhat = _truncate_state(self.xhat, self._low, self._high)

        return (self.xhat, self.P)
