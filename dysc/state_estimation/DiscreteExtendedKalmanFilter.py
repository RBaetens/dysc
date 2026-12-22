from collections.abc import Callable

import numpy as np

from ._BaseExtendedKalmanFilter import _BaseExtendedKalmanFilter
from ..systems import DiscreteNonlinearSystem


class DiscreteExtendedKalmanFilter(_BaseExtendedKalmanFilter):
    """Implementation of a Kalman filter for dynamical systems 
    obeying the following equations: 

        x_k = f(x_k-1, u_k-1) + w_k-1
        z_k = h(x_k, u_k) + v_k
    
    ### Parameters
    - system: DiscreteNonlinearSystem

        System for which the Kalman filter is built.

    - F: None | callable (Optional)

        If None, the jacobian, F, of the dynamics, f, is 
        calculated numerically every iteration. This is slow. 
        If provided, it should return the jacobian of f as a 
        function of the state (and the input). Default is None.

    - H: None | callable (Optional)
    
        If None, the jacobian, H, of the observation function, h, is 
        calculated numerically every iteration. This is slow. 
        If provided, it should return the jacobian of h as a 
        function of the state (and the input). Default is None.
    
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
                 system: DiscreteNonlinearSystem, 
                 F: Callable | None = None, 
                 H: Callable | None = None, 
                 xhat0: np.ndarray | None = None, 
                 P0: np.ndarray | None = None, 
                 periodic_variables: dict | None = None):

        super().__init__(system, F=F, H=H, xhat0=xhat0, P0=P0, periodic_variables=periodic_variables)

        if not isinstance(system, DiscreteNonlinearSystem):
            raise TypeError(f"system should be of type DiscreteNonlinearSystem but is of type {type(system)} instead.")

        return

    def __str__(self):
        return "DiscreteExtendedKalmanFilter for the system below.\n" + self.system_string
    
    def _predict(self, u: np.ndarray | None, with_input: bool) -> tuple[np.ndarray, np.ndarray]:
        """Performs one predict iteration. See predict_update() or 
        predict() for more info.
        """

        # Get the right F, then propagate state
        if self.input_allowed and with_input:
            F = self.F(self.xhat, u)
            self.xhat = self.f(self.xhat, u)
        elif self.input_allowed:
            F = self.F(self.xhat, np.zeros(self.m))
            self.xhat = self.f(self.xhat, np.zeros(self.m))
        else:
            F = self.F(self.xhat)
            self.xhat = self.f(self.xhat)

        # P
        if self.process_noise:
            if self.w.is_state_dependent:
                self.P = F @ self.P @ F.transpose() + self.Q(self.xhat)
            else:
                self.P = F @ self.P @ F.transpose() + self.Q
        else:
            self.P = F @ self.P @ F.transpose()

        return (self.xhat, self.P)

    # For documentation purposes
    reset = _BaseExtendedKalmanFilter.reset
    get_xhat = _BaseExtendedKalmanFilter.get_xhat
    set_xhat0 = _BaseExtendedKalmanFilter.set_xhat0
    get_P = _BaseExtendedKalmanFilter.get_P
    set_P0 = _BaseExtendedKalmanFilter.set_P0
    predict = _BaseExtendedKalmanFilter.predict
    update = _BaseExtendedKalmanFilter.update
    predict_update = _BaseExtendedKalmanFilter.predict_update