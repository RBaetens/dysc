import numpy as np

from ._utils import _truncate_state
from ._utils import _untruncate_observation
from .BaseKalmanFilter import BaseKalmanFilter
from ..systems import _BaseLinearSystem


class _BaseRegularKalmanFilter(BaseKalmanFilter):
    """Base class for regular (linear) Kalman filters. 
    The discrete and continuous filter share the same 
    update equations and most of the __init__() function. 
    """

    def __init__(self, 
                 system: _BaseLinearSystem, 
                 xhat0: np.ndarray | None = None, 
                 P0: np.ndarray | None = None, 
                 periodic_variables: dict | None = None):
        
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

    def _update(self, z: np.ndarray, u: np.ndarray | None, with_input: bool) -> tuple[np.ndarray, np.ndarray]:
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
