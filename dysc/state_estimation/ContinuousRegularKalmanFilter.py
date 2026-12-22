import numpy as np
from scipy.integrate import solve_ivp

from ._BaseRegularKalmanFilter import _BaseRegularKalmanFilter
from ..utils import checks
from ..systems import ContinuousLinearSystem


class ContinuousRegularKalmanFilter(_BaseRegularKalmanFilter):
    """Implementation of a Kalman filter for dynamical systems 
    obeying the following equations: 

        x' = F x(t) + B u(t) + w(t)
        z(t) = H x(t) + D u(t) + v(t)
    
    ### Parameters
    - system: ContinuousLinearSystem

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

    def __init__(self, 
                 system: ContinuousLinearSystem, 
                 dt: float | int, 
                 xhat0: np.ndarray | None = None, 
                 P0: np.ndarray | None = None, 
                 periodic_variables: dict | None = None, 
                 num: int = 10):
        
        super().__init__(system, xhat0=xhat0, P0=P0, periodic_variables=periodic_variables)

        if not isinstance(system, ContinuousLinearSystem):
            raise TypeError(f"system should be of type ContinuousLinearSystem but is of type {type(system)} instead.")
        
        checks.is_strict_pos_int(num, "num")
        self.num = num
        checks.is_strict_pos_num(dt, "dt")
        self.dt = dt
        self.t_eval = np.linspace(0, dt, num=num)

        return

    def __str__(self):
        return "ContinuousRegularKalmanFilter for the system below.\n" + self.system_string

    def _predict(self, u: np.ndarray | None, with_input: bool) -> tuple[np.ndarray, np.ndarray]:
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
                Q_arr = np.zeros((self.num, self.n, self.n))
                for i in np.arange(self.num):
                    Q_arr[i, :, :] = self.Q(x[:, i])

                def P_ivp(t, P):
                    Qt = Q_arr[np.argmax(self.t_eval >= t), :, :]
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

    # For documentation purposes
    reset = _BaseRegularKalmanFilter.reset
    get_xhat = _BaseRegularKalmanFilter.get_xhat
    set_xhat0 = _BaseRegularKalmanFilter.set_xhat0
    get_P = _BaseRegularKalmanFilter.get_P
    set_P0 = _BaseRegularKalmanFilter.set_P0
    predict = _BaseRegularKalmanFilter.predict
    update = _BaseRegularKalmanFilter.update
    predict_update = _BaseRegularKalmanFilter.predict_update