import numpy as np

from ._BaseRegularKalmanFilter import _BaseRegularKalmanFilter
from ..systems import DiscreteLinearSystem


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

    def __init__(self, 
                 system: DiscreteLinearSystem, 
                 xhat0: np.ndarray | None = None, 
                 P0: np.ndarray | None = None, 
                 periodic_variables: dict | None = None):
        
        super().__init__(system, xhat0=xhat0, P0=P0, periodic_variables=periodic_variables)

        if not isinstance(system, DiscreteLinearSystem):
            raise TypeError(f"system should be of type DiscreteLinearSystem but is of type {type(system)} instead.")

    def __str__(self):
        return "DiscreteRegularKalmanFilter for the system below.\n" + self.system_string

    def _predict(self, u: np.ndarray | None, with_input: bool) -> tuple[np.ndarray, np.ndarray]:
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

    # For documentation purposes
    reset = _BaseRegularKalmanFilter.reset
    get_xhat = _BaseRegularKalmanFilter.get_xhat
    set_xhat0 = _BaseRegularKalmanFilter.set_xhat0
    get_P = _BaseRegularKalmanFilter.get_P
    set_P0 = _BaseRegularKalmanFilter.set_P0
    predict = _BaseRegularKalmanFilter.predict
    update = _BaseRegularKalmanFilter.update
    predict_update = _BaseRegularKalmanFilter.predict_update