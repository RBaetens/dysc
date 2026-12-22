from collections.abc import Callable

import numpy as np
from scipy.integrate import solve_ivp

from ._BaseExtendedKalmanFilter import _BaseExtendedKalmanFilter
from ..utils import checks
from ..systems import ContinuousNonlinearSystem


class ContinuousExtendedKalmanFilter(_BaseExtendedKalmanFilter):
    """Implementation of a Kalman filter for dynamical systems 
    obeying the following equations: 

        x' = f(x(t), u(t)) + w(t)
        z(t) = h(x(t), u(t)) + v(t)
    
    ### Parameters
    - system: ContinuousNonlinearSystem

        System for which the Kalman filter is built.

    - dt: float

        Sampling time for which the filter is constructed.
    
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
                 system: ContinuousNonlinearSystem, 
                 dt: float | int, 
                 F: Callable | None = None, 
                 H: Callable | None = None, 
                 xhat0: np.ndarray | None = None, 
                 P0: np.ndarray | None = None, 
                 periodic_variables: dict | None = None, 
                 num: int = 10):
        
        super().__init__(system, F=F, H=H, xhat0=xhat0, P0=P0, periodic_variables=periodic_variables)

        if not isinstance(system, ContinuousNonlinearSystem):
            raise TypeError(f"system should be of type ContinuousNonlinearSystem but is of type {type(system)} instead.")

        checks.is_strict_pos_int(num, "num")
        self.num = num
        checks.is_strict_pos_num(dt, "dt")
        self.dt = dt
        self.t_eval = np.linspace(0, dt, num=num)

        return
    
    def __str__(self):
        return "ContinuousExtendedKalmanFilter for the system below.\n" + self.system_string
    
    def _predict(self, u: np.ndarray | None, with_input: bool) -> tuple[np.ndarray, np.ndarray]:
        """Performs one predict iteration. See predict_update() or 
        predict() for more info.
        """
        
        # xhat
        if self.input_allowed and with_input:
            def f_ivp(t, x):
                return self.f(x, u)
        elif self.input_allowed:
            def f_ivp(t, x):
                return self.f(x, np.zeros(self.m))
        else:
            def f_ivp(t, x):
                return self.f(x)
            
        ivp_res = solve_ivp(f_ivp, (0, self.dt), self.xhat, t_eval=self.t_eval)

        if ivp_res.status == 0:
            x = ivp_res.y
        else:
            raise RuntimeError("scipy.integrate.solve_ivp failed during predict step for x")
        self.xhat = x[:, -1]

        # F
        F_arr = np.zeros((self.num, self.n, self.n))
        if self.input_allowed and with_input:
            for i in np.arange(self.num):
                F_arr[i, :, :] = self.F(x[:, i], u)
        elif self.input_allowed:
            for i in np.arange(self.num):
                F_arr[i, :, :] = self.F(x[:, i], np.zeros(self.m))
        else:
            for i in np.arange(self.num):
                F_arr[i, :, :] = self.F(x[:, i])

        # P
        if self.process_noise:
            if self.w.is_state_dependent:
                Q_arr = np.zeros((self.num, self.n, self.n))
                for i in np.arange(self.num):
                    Q_arr[i, :, :] = self.Q(x[:, i])

                def P_ivp(t, P):
                    t_idx = np.argmax(self.t_eval >= t)
                    Ft = F_arr[t_idx, :, :]
                    Qt = Q_arr[t_idx, :, :]
                    res = (Ft @ P.reshape((self.n, self.n))) + (P.reshape((self.n, self.n)) @ Ft.transpose()) + Qt
                    return res.flatten()
            else:
                def P_ivp(t, P):
                    t_idx = np.argmax(self.t_eval >= t)
                    Ft = F_arr[t_idx, :, :]
                    res = (Ft @ P.reshape((self.n, self.n))) + (P.reshape((self.n, self.n)) @ Ft.transpose()) + self.Q
                    return res.flatten()
        else:
            def P_ivp(t, P):
                t_idx = np.argmax(self.t_eval >= t)
                Ft = F_arr[t_idx, :, :]
                res = (Ft @ P.reshape((self.n, self.n))) + (P.reshape((self.n, self.n)) @ Ft.transpose())
                return res.flatten()
        
        ivp_res = solve_ivp(P_ivp, (0, self.dt), self.P.flatten(), t_eval=self.t_eval)

        if ivp_res.status == 0:
            P = ivp_res.y
        else:
            raise RuntimeError("scipy.integrate.solve_ivp failed during predict step for P")
        self.P = P[:, -1].reshape((self.n, self.n))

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