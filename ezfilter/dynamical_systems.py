import numpy as np
from scipy.integrate import solve_ivp

from . import _checks
from .noise import _BaseNoise



class _BaseLinearSystem():
    """Base class for linear (continuous and discrete) systems."""

    def __init__(self, F, B=None, w=None, H=None, D=None, v=None, x0=None):
        # Handle F
        _checks.is_square_mat(F, "F")
        self.F = F
        self.n = F.shape[0]

        # Handle B
        if B is None:
            self.B = None
            self.D = None
            self.m = 0
            self.input_allowed = False
        else:
            _checks.is_mat(B, "B")
            self.B = B
            self.m = B.shape[1]
            self.input_allowed = True

        # Handle w
        if w is None:
            self.process_noise = False
        elif not isinstance(w, _BaseNoise):
            raise TypeError(f"'w' should be None or a noise object, but is of type {type(w)} instead.")
        else:
            if w.n != self.n:
                raise ValueError(f"'w' should generate samples of size {self.n}, but gives {w.n} instead.")
            self.process_noise = True
        self.w = w
        
        # Handle H
        if H is None:
            self.H = None
            self.D = None
            self.v = None
            self.p = 0
            self.output_allowed = False
            self.D_defined = False
            self.observation_noise = False
        else:
            _checks.is_mat(H, "H")
            self.H = H
            self.p = H.shape[0]
            self.output_allowed = True

            # Handle D
            if self.input_allowed:
                if D is None:
                    self.D = None
                    self.D_defined = False
                else:
                    _checks.is_mat(D, "D")
                    self.D = D
                    self.D_defined = True

            # Handle v
            if v is None:
                self.observation_noise = False
            elif not isinstance(v, _BaseNoise):
                raise TypeError(f"'v' should be None or a noise object, but is of type {type(v)} instead.")
            else:
                if v.n != self.p:
                    raise ValueError(f"'v' should generate samples of size {self.p}, but gives {w.n} instead.")
                self.observation_noise = True
            self.v = v
        
        # Handle x0
        if x0 is None:
            self.x = None
            self.state_defined = False
        else:
            _checks.is_vec(x0, 'x0')
            self.x = x0
            self.state_defined = True
        
        # Check n
        if self.input_allowed:
            if self.B.shape[0] != self.n:
                raise ValueError(f"'F' is a {self.n}x{self.n} matrix, so 'B' should have {self.n} row(s), but is of shape {self.B.shape} instead.")
        if self.output_allowed:
            if self.H.shape[1] != self.n:
                raise ValueError(f"'F' is a {self.n}x{self.n} matrix, so 'H' should have {self.n} column(s), but is of shape {self.H.shape} instead.")
        if self.state_defined:
            if self.x.shape[0] != self.n:
                raise ValueError(f"'F' is a {self.n}x{self.n} matrix, so 'x0' should have {self.n} element(s), but is of shape {self.x.shape} instead.")
        
        # Check m and p
        if self.D_defined:
            if self.D.shape[1] != self.m:
                raise ValueError(f"'B' is a {self.n}x{self.m} matrix, so 'D' should have {self.m} column(s), but is of shape {self.D.shape} instead.")
            if self.D.shape[0] != self.p:
                raise ValueError(f"'H' is a {self.p}x{self.n} matrix, so 'D' should have {self.p} row(s), but is of shape {self.D.shape} instead.")

        return
    
    def get_state(self):
        """Get the state of the system.
        
        ### Returns
            - self.x: array

                1D numpy array of size n.
        """
        return self.x
    
    def set_state(self, x):
        """Assign a state to the system.
        
        ### Parameters
            - x: array

                Should be a 1D numpy array of size n.
        """
        # Check and set state
        if x is None:
            self.x = None
            self.state_defined = False
        else:
            _checks.is_vec(x, 'x')
            if x.shape[0] != self.n:
                raise ValueError(f"'F' is a {self.n}x{self.n} matrix, so 'x' should have {self.n} element(s), but is of shape {x.shape} instead.")
            self.x = x
            self.state_defined = True
        return

class DiscreteLinearSystem(_BaseLinearSystem):
    """Discrete linear dynamical system.
    
    Implementation of a dynamical system obeying the following 
    equations: 

        x_k = F x_{k-1} + B u_k + w_k
        z_k = H x_k + D u_k + v_k

    This system can be simulated. 

    ### Parameters
    - F: array

        Square matrix (n, n) representing the state-transition model.
    
    - B: None or array (Optional)

        Matrix (n, m) representing the control-input model. 
        Default is None.
    
    - w: None or noise object (Optional)

        Process noise generating samples of size n.
    
    - H: None or array (Optional)

        Matrix (p, n) representing the observation model.
        Default is None.

    - D: None or array (Optional)

        Matrix (p, m) representing effect of input on observations. 
        Default is None.
    
    - v: None or noise object (Optional)
    
        Observation noise generating samples of size p.

    - x0: None or array (Optional)

        Vector (n, ) giving initial state of the system. 
        Default is None.
    
    ### Attributes
    - n: int

        Dimension of the state space.
    
    - m: int

        Dimension of the inputs.

    - p: int

        Dimension of the observations.
    
    - state_defined: bool

        Whether the system has an (initial) state.

    - input_allowed: bool

        Whether the system takes control inputs.
    
    - process_noise: bool

        Whether process noise is added to the system.

    - output_allowed: bool

        Whether the system returns observations.

    - D_defined: bool

        Whether D is defined.

    - observation_noise: bool

        Whether observation noise is added to the system.
    """

    def __str__(self):
        """To print a DiscreteLinearSystem."""

        res = "DiscreteLinearSystem:\n" + "x_k = \n" + str(self.F) + " * x_k-1"
        if self.input_allowed:
            res = res + " +\n" + str(self.B) + " * u_k"
        if self.output_allowed:
            res = res + "\n\ny_k = \n" + str(self.H) + " * x_k"
        if self.D_defined:
            res = res + " +\n" + str(self.D) + " * u_k"
        if self.state_defined:
            res = res + "\n\nx = " + str(self.x)

        return res

    def run(self, u=None, k=1, update_state=True, last_state=False):
        """Simulate the dynamical system.

        ### Parameters
        - u: None or array (Optional)

            ...

        - k: int (Optional)

            Amount of steps of the discrete system to simulate.

        - update_state: bool (Optional)

            Whether to set self.x to the end result of the simulation.

        - last_state: bool (Optional)

            ...
        
        ### Returns
        ...
        """
        # Check if state is defined
        if not self.state_defined:
            raise RuntimeError("Tried to run linear system but state x is not defined. The state can be defined using set_state() or during initialization.")
        
        # Check input arguments
        _checks.is_bool(update_state, "update_state")
        _checks.is_bool(last_state, "last_state")

        if u is None:
            run_with_input = False
            _checks.is_int(k, 'k')
        else:
            run_with_input = True
            if not self.input_allowed:
                raise RuntimeError("Tried to run linear system with input 'u' but matrix B is not defined.")
            
            try:
                _checks.is_vec(u, "u")
                u = u.reshape((-1, 1))
            except(ValueError):
                _checks.is_mat(u, "u")
            
            if u.shape[0] != self.m:
                raise ValueError(f"'u' contains column vectors of shape ({u.shape[0]}, 1), which is not compatible with matrix B of shape {self.B.shape}.")
            k = u.shape[1]
        
        ### Calculate next state(s) and output(s)
        ## One step
        if k == 1:
            # Next state
            if run_with_input:
                x1 = (np.matmul(self.A, self.x.reshape((-1, 1))) + np.matmul(self.B, u)).flatten()
            else:
                x1 = np.matmul(self.A, self.x.reshape((-1, 1))).flatten()
            
            # Next output
            if self.output_allowed:
                if not(self.D is None) and run_with_input:
                    y0 = (np.matmul(self.C, self.x.reshape((-1, 1))) + np.matmul(self.D, u)).flatten()
                else:
                    y0 = np.matmul(self.C, self.x.reshape((-1, 1))).flatten()
                res = (self.x, y0)
            else:
                res = self.x
            
            # Update state
            if update_state:
                self.x = x1
            
        ## Multiple steps
        else:
            # Next states
            if last_state:
                k_x = k+1
            else:
                k_x = k
            
            x = np.zeros((self.n, k_x))
            x[:, 0] = self.x

            if run_with_input:
                for i in np.arange(k_x-1):
                    x[:, i+1] = (np.matmul(self.A, x[:, i].reshape((-1, 1))) + np.matmul(self.B, u[:, i].reshape((-1, 1)))).flatten()
            else:
                for i in np.arange(k_x-1):
                    x[:, i+1] = np.matmul(self.A, x[:, i].reshape((-1, 1))).flatten()

            # Next outputs
            if self.output_allowed:
                y = np.zeros((self.p, k))
                if not(self.D is None) and run_with_input:
                    for i in np.arange(k):
                        y[:, i] = (np.matmul(self.C, x[:, i].reshape((-1, 1))) + np.matmul(self.D, u[:, i].reshape((-1, 1)))).flatten()
                else:
                    for i in np.arange(k):
                        y[:, i] = np.matmul(self.C, x[:, i].reshape((-1, 1))).flatten()
                res = (x, y)
            else:
                res = x
            
            # Update state
            if update_state:
                self.x = x[:, -1]

        return res

class ContinuousLinearSystem(_BaseLinearSystem):
    def __str__(self):
        res = "ContinuousLinearSystem:\n"
        if self.system_defined:
            res = res + "x'(t) = \n" + str(self.A) + " * x(t)"
            if self.input_allowed:
                res = res + " +\n" + str(self.B) + " * u(t)"
            if self.output_allowed:
                res = res + "\n\ny(t) = \n" + str(self.C) + " * x(t)"
            if self.D_defined:
                res = res + " +\n" + str(self.D) + " * u(t)"
            if self.state_defined:
                res = res + "\n\nx = " + str(self.x)
        else:
            res = res + "    Not defined"
        return res

    def run(self):
        return



class _BaseNonlinearSystem():
    def __init__(self, f=None, n=None, m=None, v=None, g=None, p=None, w=None, x0=None):
        # Handle f
        if f is None:
            self.f = None
            self.n = None
            self.m = None
            self.v = None
            self.g = None
            self.p = None
            self.w = None
            self.x = None
            self.system_defined = False
            self.state_defined = False
            self.input = False
            self.output = False
            self.g_input = False
            self.process_noise = False
            self.measurement_noise = False
        else:
            if not callable(f):
                raise TypeError("'f' should be either None or a callable function.")
            f_argcount = f.__code__.co_argcount
            if f_argcount == 1:
                self.input = False
            elif f_argcount == 2:
                self.input = True
            else:
                raise ValueError(f"'f' should take 1 or 2 arguments (not counting *args and **kwargs) but it takes {f_argcount} instead.")
            self.f = f
            self.system_defined = True

            # Handle n & m
            if n is None:
                raise TypeError("'n' is None but should be an integer if 'f' is not None.")
            elif (m is None) and self.input:
                raise TypeError("'m' can't be None if 'f' takes 2 arguments.")
            elif (m is None):
                _checks.is_int(n, "n")
                self.n = n
                self.m = None
            else:
                _checks.is_int(n, "n")
                _checks.is_int(m, "m")
                self.n = n
                self.m = m
            
            # Handle v
            if v is None:
                self.v = None
                self.process_noise = False
            else:
                if not isinstance(v, _BaseNoise):
                    raise TypeError(f"'v' should be a noise process from statespace.noise.processes, but is of type {type(v)}.")
                if v.n != self.n:
                    raise ValueError(f"'v' produces {v.n}-dimesional noise while the systems has a {self.n}-dimesional state.")
                self.v = v
                self.process_noise = True

            # Handle g
            if g is None:
                self.g = None
                self.p = None
                self.w = None
                self.output = False
                self.g_input = False
                self.measurement_noise = False

            else:
                if not callable(g):
                    raise TypeError("'g' should be either None or a callable function.")
                g_argcount = g.__code__.co_argcount
                if self.input:
                    if g_argcount == 1:
                        self.g_input = False
                    elif g_argcount == 2:
                        self.g_input = True
                    else:
                        raise ValueError(f"'g' should take 1 or 2 arguments (not counting *args and **kwargs) but it takes {g_argcount} instead.")
                else:
                    self.g_input = False
                    if g_argcount != 1:
                        raise ValueError(f"'g' should take 1 argument (not counting *args and **kwargs) but it takes {g_argcount} instead.")
                self.g = g
                self.output = True
            
                # Handle p
                if p is None:
                    raise TypeError("'p' is None but should be an integer if g is not None.")
                else:
                    _checks.is_int(p, "p")
                    self.p = p
                
                # Handle w
                if w is None:
                    self.w = None
                    self.measurement_noise = False
                else:
                    if not isinstance(v, _BaseNoise):
                        raise TypeError(f"'v' should be a noise process from statespace.noise.processes, but is of type {type(v)}.")
                    if w.n != self.p:
                        raise ValueError(f"'w' produces {w.n}-dimesional noise while the systems has a {self.p}-dimesional output.")
                    self.w = w
                    self.measurement_noise = True

            # Handle x0
            if x0 is None:
                self.x = None
                self.state_defined = False
            else:
                _checks.is_vec(x0, 'x0')
                if x0.size != self.n:
                    raise ValueError(f"'x0' should have size {self.n} but has size {x0.size} instead.")
                self.x = x0
                self.state_defined = True
            
            # Check that f and g accept and return arrays of the right size
            if self.system_defined:
                x_dummy = np.zeros(self.n)
                if self.input:
                    u_dummy = np.zeros(self.m)
                    try:
                        x1_dummy = self.f(x_dummy, u_dummy)
                    except:
                        raise ValueError(f"'f' should take 1D numpy arrays of size {self.n} and {self.m} as first and second argument.")
                else:
                    try:
                        x1_dummy = self.f(x_dummy)
                    except:
                        raise ValueError(f"'f' should take a 1D numpy array of size {self.n} as its argument.")
                _checks.is_vec(x1_dummy, "return value of f")
                if x1_dummy.size != self.n:
                    raise ValueError(f"'f' should return a 1D numpy of size {self.n} but returns array of size{x1_dummy.size} instead.")
                
                if self.output:
                    if self.g_input:
                        try:
                            y0_dummy = self.g(x_dummy, u_dummy)
                        except:
                            raise ValueError(f"'g' should take 1D numpy arrays of size {self.n} and {self.m} as first and second argument.")
                    else:
                        try:
                            y0_dummy = self.g(x_dummy)
                        except:
                            raise ValueError(f"'g' should take a 1D numpy array of size {self.n} as its argument.")
                    _checks.is_vec(y0_dummy, "return value of g")
                    if y0_dummy.size != self.p:
                        raise ValueError(f"'g' should return a 1D numpy of size {self.p} but returns array of size{x1_dummy.size} instead.")            

        return
    
    def get_state(self):
        return self.x
    
    def set_state(self, x):
        # Check if system is defined
        if not self.system_defined:
            raise RuntimeError("Tried to assign state to nonlinear system but function f is not defined.")
        
        # Check and set state
        if x is None:
            self.x = None
            self.state_defined = False
        else:
            _checks.is_vec(x, 'x')
            self.x = x
            self.state_defined = True
        return

class DiscreteNonlinearSystem(_BaseNonlinearSystem):
    def __str__(self):
        res = "DiscreteNonlinearSystem:\n"
        if self.system_defined:
            res = res + "x_k+1 = f(x_k"
            if self.input:
                res = res + ", u_k"
            res = res + ")"

            if self.output:
                res = res + "\ny_k = g(x_k"
                if self.g_input:
                    res = res + ", u_k"
                res = res + ")"
            
            if self.state_defined:
                res = res + "\nx = " + str(self.x)

        else:
            res = res + "    Not defined"

        return res
    
    def run(self, u=None, k=1, update_state=True, last_state=False):
        # Check if system and state are defined
        if not self.system_defined:
            raise RuntimeError("Tried to run nonlinear system but function f is not defined.")
        if not self.state_defined:
            raise RuntimeError("Tried to run nonlinear system but state x is not defined. The state can be defined using set_state() or during initialization.")
        
        # Check input arguments
        _checks.is_bool(update_state, "update_state")
        _checks.is_bool(last_state, "last_state")

        if u is None:
            run_with_input = False
            if self.input:
                raise RuntimeError("Tried to run nonlinear system without input 'u' but system is defined as x_k+1 = f(x_k, u_k).")
            _checks.is_int(k, 'k')
        else:
            run_with_input = True
            if not self.input:
                raise RuntimeError("Tried to run nonlinear system with input 'u' but system is defined as x_k+1 = f(x_k).")
            
            try:
                _checks.is_vec(u, "u")
                u = u.reshape((-1, 1))
            except(ValueError):
                _checks.is_mat(u, "u")
            
            if u.shape[0] != self.m:
                raise ValueError(f"'u' should have size {self.m} along axis 0 but is of shape {u.shape} instead.")
            
            k = u.shape[1]
        
        ### Calculate next state(s) and output(s)
        ## One step
        if k == 1:
            # Next state
            if run_with_input:
                x1 = self.f(self.x, u[:, 0])
            else:
                x1 = self.f(self.x)
            
            # Next output
            if self.output:
                if self.g_input and run_with_input:
                    y0 = self.g(self.x, u[:, 0])
                else:
                    y0 = self.g(self.x)
                res = (self.x, y0)
            else:
                res = self.x
            
            # Update state
            if update_state:
                self.x = x1
            
        ## Multiple steps
        else:
            # Next states
            if last_state:
                k_x = k+1
            else:
                k_x = k
            
            x = np.zeros((self.n, k_x))
            x[:, 0] = self.x

            if run_with_input:
                for i in np.arange(k_x-1):
                    x[:, i+1] = self.f(x[:, i], u[:, i])
            else:
                for i in np.arange(k_x-1):
                    x[:, i+1] = self.f(x[:, i])

            # Next outputs
            if self.output:
                y = np.zeros((self.p, k))
                if self.g_input and run_with_input:
                    for i in np.arange(k):
                        y[:, i] = self.g(x[:, i], u[:, i])
                else:
                    for i in np.arange(k):
                        y[:, i] = self.g(x[:, i])
                res = (x, y)
            else:
                res = x
            
            # Update state
            if update_state:
                self.x = x[:, -1]

        return res

class ContinuousNonlinearSystem(_BaseNonlinearSystem):
    def __str__(self):
        res = "ContinuousNonlinearSystem:\n"
        if self.system_defined:
            res = res + "x'(t) = f(x(t)"
            if self.input:
                res = res + ", u(t)"
            res = res + ")"

            if self.output:
                res = res + "\ny(t) = g(x(t)"
                if self.g_input:
                    res = res + ", u(t)"
                res = res + ")"
            
            if self.state_defined:
                res = res + "\nx = " + str(self.x)

        else:
            res = res + "    Not defined"

        return res

    def run(self, T, u=None, update_state=True, num=100, endpoint=False):
        # Check if system and state are defined
        if not self.system_defined:
            raise RuntimeError("Tried to run nonlinear system but function f is not defined.")
        if not self.state_defined:
            raise RuntimeError("Tried to run nonlinear system but state x is not defined. The state can be defined using set_state() or during initialization.")
        
        # Check input arguments
        _checks.is_bool(update_state, "update_state")
        _checks.is_bool(endpoint, "endpoint")
        _checks.is_num(T, "T")
        if T <= 0:
            raise ValueError("'T' should be a positive number.")
        _checks.is_int(num, "num")
        if num <= 0:
            raise ValueError("'num' should be a positive integer.")

        if u is None:
            run_with_input = False
            if self.input:
                raise RuntimeError("Tried to run nonlinear system without input 'u' but system is defined as x_k+1 = f(x_k, u_k).")
        else:
            run_with_input = True
            if not self.input:
                raise RuntimeError("Tried to run nonlinear system with input 'u' but system is defined as x_k+1 = f(x_k).")
            
            if not callable(u):
                raise TypeError("'u' should be either None or a callable function.")
            u_argcount = u.__code__.co_argcount
            if u_argcount != 1:
                raise ValueError(f"'u' should be a function of one variable, like u(t), but takes {u_argcount} arguments.")
            
            try:
                ut = u(0.0)
                _checks.is_vec(ut, "output of u")
            except:
                raise ValueError("'u' should accept scalar floats as input.")
            if ut.size != self.p:
                raise ValueError(f"'u' should give result of length {self.p} but result has length {ut.size} instead.")
        
        # Define initial value problem
        t_eval = np.linspace(0, T, num=num, endpoint=endpoint)

        if run_with_input:
            if self.process_noise:
                v_samples = self.v.sample(k=num) # can't generate noise in f_ivp cause than solver might not converge
                def f_ivp(t, x):
                    ut = u(t)
                    vt = v_samples[:, np.argmax(t_eval > t)]
                    return self.f(x, ut) + vt

            else:
                def f_ivp(t, x):
                    ut = u(t)
                    return self.f(x, ut)
            
        else:
            if self.process_noise:
                v_samples = self.v.sample(k=num)
                def f_ivp(t, x):
                    vt = v_samples[:, np.argmax(t_eval > t)]
                    return self.f(x) + vt
            else:
                def f_ivp(t, x):
                    return self.f(x)
        
        # Solve initial value problem and unpack solution
        ivp_res = solve_ivp(f_ivp, (0, T), self.x, t_eval=t_eval)

        if ivp_res.status == 0:
            t = ivp_res.t
            x = ivp_res.y
        else:
            raise RuntimeError("scipy.integrate.solve_ivp failed")
        
        # Calculate corresponding outputs
        if self.output:
            npts = x.shape[1]
            y = np.zeros((self.p, npts))

            if self.g_input and run_with_input:
                for i in np.arange(npts):
                    y[:, i] = self.g(x[:, i], u(t[i]))
            
            else:
                for i in np.arange(npts):
                    y[:, i] = self.g(x[:, i])
            
            if self.measurement_noise:
                w_samples = self.w.sample(k=num)
                y = y + w_samples

            res = (t, x, y)
        else:
            res = (t, x)
        
        # Update state
        if update_state:
            self.x = x[:, -1]

        return res
