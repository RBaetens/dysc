import numpy as np
from scipy.integrate import solve_ivp



class ExtendedKalmanFilter():
    def __init__(self, f, F, W, n, V, p, dt, x=None, P=None, num=10):
        self.f = f
        self.F = F
        self.W = W
        self.n = n
        self.V = V
        self.p = p
        self.dt = dt
        self.time_arr = np.linspace(0, self.dt, num=num, endpoint=True)
        if not(x is None):
            self.x = x
            self.P = P
            self.ready = True
        else:
            self.x = None
            self.P = None
            self.ready = False
        return
    
    def set_state(self, x):
        self.x = x
        return
    
    def get_state(self):
        return self.x

    def set_P(self, P):
        self.P = P
        return
    
    def get_P(self):
        return self.P
    
    def update(self, z):
        if self.ready:
            # Predict step
            def f_ivp(t, x):
                return self.f(x)
            ivp_res = solve_ivp(f_ivp, (0, self.dt), self.x, t_eval=self.time_arr)
            if ivp_res.status == 0:
                x = ivp_res.y
            else:
                raise RuntimeError("scipy.integrate.solve_ivp failed during update step for x")
            x_pred = x[:, -1]
            
            def P_ivp(t, P):
                xt = x[:, np.argmax(self.time_arr >= t)]
                Ft = self.F(xt)
                res = (Ft @ P.reshape((self.n, self.n))) + (P.reshape((self.n, self.n)) @ Ft.transpose()) + self.W
                return res.flatten()
            ivp_res = solve_ivp(P_ivp, (0, self.dt), self.P.flatten(), t_eval=self.time_arr)
            if ivp_res.status == 0:
                P = ivp_res.y
            else:
                raise RuntimeError("scipy.integrate.solve_ivp failed during update step for P")
            P_pred = P[:, -1].reshape((self.n, self.n))

            # Update step
            K = P_pred @ np.linalg.inv(P_pred + self.V)
            x_upd = x_pred + (K @ (z - x_pred).reshape((-1, 1))).flatten()
            P_upd = (np.eye(self.n) - K) @ P_pred

            self.x = x_upd
            self.P = P_upd

        else:
            self.x = z
            self.P = self.V
            self.ready = True
            
        return
    
    def filter_arr(self, z_arr):
        state_arr = np.zeros(z_arr.shape)
        for i in np.arange(z_arr.shape[0]):
            self.update(z_arr[i])
            state_arr[i] = self.get_state().flatten()
        return state_arr

class RelaxedExtendedKalmanFilter():
    def __init__(self, f, F, W, n, V, p, dt, x=None, P=None, num=10):
        self.f = f
        self.F = F
        self.W = W
        self.n = n
        self.V = V
        self.p = p
        self.dt = dt
        self.time_arr = np.linspace(0, self.dt, num=num, endpoint=True)
        if not(x is None):
            self.x = x
            self.P = P
            self.ready = True
        else:
            self.x = None
            self.P = None
            self.ready = False
        return
    
    def set_state(self, x):
        self.x = x
        return
    
    def get_state(self):
        return self.x

    def set_P(self, P):
        self.P = P
        return
    
    def get_P(self):
        return self.P
    
    def update(self, z):
        if self.ready:
            # Predict step
            def f_ivp(t, x):
                return self.f(x)
            ivp_res = solve_ivp(f_ivp, (0, self.dt), self.x, t_eval=self.time_arr)
            if ivp_res.status == 0:
                x = ivp_res.y
            else:
                raise RuntimeError("scipy.integrate.solve_ivp failed during update step for x")
            x_pred = x[:, -1]
            
            def P_ivp(t, P):
                xt = x[:, np.argmax(self.time_arr >= t)]
                Ft = self.F(xt)
                res = (Ft @ P.reshape((self.n, self.n))) + (P.reshape((self.n, self.n)) @ Ft.transpose()) + self.W(xt)
                return res.flatten()
            ivp_res = solve_ivp(P_ivp, (0, self.dt), self.P.flatten(), t_eval=self.time_arr)
            if ivp_res.status == 0:
                P = ivp_res.y
            else:
                raise RuntimeError("scipy.integrate.solve_ivp failed during update step for P")
            P_pred = P[:, -1].reshape((self.n, self.n))

            # Update step
            K = P_pred @ np.linalg.inv(P_pred + self.V(x_pred))
            x_upd = x_pred + (K @ (z - x_pred).reshape((-1, 1))).flatten()
            P_upd = (np.eye(self.n) - K) @ P_pred

            self.x = x_upd
            self.P = P_upd

        else:
            self.x = z
            self.P = self.V(z)
            self.ready = True
            
        return
    
    def filter_arr(self, z_arr):
        state_arr = np.zeros(z_arr.shape)
        for i in np.arange(z_arr.shape[0]):
            self.update(z_arr[i])
            state_arr[i] = self.get_state().flatten()
        return state_arr