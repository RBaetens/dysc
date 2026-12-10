import numpy as np
from scipy.integrate import solve_ivp

from . import _checks
from .noise import _BaseNoise


####################
# HELPER FUNCTIONS #
####################

def _uarr2ut(uarr, T):
    """Convert an input array to a function of time, 
    defined on the interval [0, T]. To enable 'sample and hold' 
    simulation of the continuous systems"""

    t_axis = np.linspace(0, T, num=uarr.shape[1])
    def ut(t):
        return uarr[:, np.argmax(t_axis>t)]
    
    return ut


###############################
# MOST FUNDAMENTAL BASE CLASS #
###############################

class _BaseSystem():
    """Most fundamental base class for dynamical systems.
    Provides the get_state() and set_state() methods.
    """

    def __init__(self):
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
            _checks.is_vec_n(x, self.n, "x")
            self.x = x
            self.state_defined = True
        return
    

##################
# LINEAR SYSTEMS #
##################

class _BaseLinearSystem(_BaseSystem):
    """Base class for linear (continuous and discrete) systems."""

    def __init__(self, F, B=None, w=None, H=None, D=None, v=None, x0=None):
        super().__init__()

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
            if self.input_allowed and not (D is None):
                _checks.is_mat(D, "D")
                self.D = D
                self.D_defined = True
            else:
                self.D = None
                self.D_defined = False

            # Handle v
            if v is None:
                self.observation_noise = False
            elif not isinstance(v, _BaseNoise):
                raise TypeError(f"'v' should be None or a noise object, but is of type {type(v)} instead.")
            else:
                if v.n != self.p:
                    raise ValueError(f"'v' should generate samples of size {self.p}, but gives {v.n} instead.")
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
    
class DiscreteLinearSystem(_BaseLinearSystem):
    """Discrete linear dynamical system.
    
    Implementation of a dynamical system obeying the following 
    equations: 

        x_k = F x_k-1 + B u_k-1 + w_k-1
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
            res = res + " +\n" + str(self.B) + " * u_k-1"
        if self.process_noise:
            res = res + " + w_k-1"
        if self.output_allowed:
            res = res + "\n\nz_k = \n" + str(self.H) + " * x_k"
        if self.D_defined:
            res = res + " +\n" + str(self.D) + " * u_k"
        if self.observation_noise:
            res = res + " + v_k"
        if self.state_defined:
            res = res + "\n\nx = \n" + str(self.x.reshape((-1, 1)))

        return res

    def run(self, k=1, u=None, update_state=True, include_x0=False):
        """Simulate the dynamical system.

        ### Parameters
        - k: int (Optional)
        
            Amount of steps of the discrete system to simulate.
            
        - u: None or array (Optional)

            Inputs to the dynamical system, of size (m, q). 
            'q' overwrites 'k' if u is not None.
            Default is None.

        - update_state: bool (Optional)

            Whether to set self.x to the end result of the simulation.
        
        - include_x0: bool (Optional)

            Whether to include the initial state in the output.
        
        ### Returns
        - res: tuple
            (x, z) where x are the simulated states and z the corresponding 
            observations or None for a system without observations. 
            x and z are arrays of size n and p if a=1, and of 
            size (n, a) and (p, a) if a>1, where a is the number of inputs 
            or steps, plus one if include_x0 is True.
        """

        # Check if state is defined
        if not self.state_defined:
            raise RuntimeError("Tried to run linear system but state x is not defined. The state can be defined using set_state() or during initialization.")
        
        # Check input arguments
        _checks.is_bool(update_state, "update_state")
        _checks.is_bool(include_x0, "include_x0")

        if u is None:
            run_with_input = False
            _checks.is_strict_pos_int(k, 'k')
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
            if self.process_noise:
                if self.w.is_state_dependent:
                    w0 = self.w.sample(self.x).reshape((-1, 1))
                else:
                    w0 = self.w.sample().reshape((-1, 1))
            else:
                w0 = np.zeros((self.n, 1))

            if run_with_input:
                x1 = np.matmul(self.F, self.x.reshape((-1, 1))) + np.matmul(self.B, u) + w0
            else:
                x1 = np.matmul(self.F, self.x.reshape((-1, 1))) + w0
            
            # Next output
            if self.output_allowed:
                if self.observation_noise:
                    if self.v.is_state_dependent:
                        v0 = self.v.sample(self.x).reshape((-1, 1))
                        v1 = self.v.sample(x1.flatten()).reshape((-1, 1))
                    else:
                        v0 = self.v.sample().reshape((-1, 1))
                        v1 = self.v.sample().reshape((-1, 1))
                else:
                    v0 = np.zeros((self.p, 1))
                    v1 = np.zeros((self.p, 1))

                if self.D_defined and run_with_input:
                    z1 = np.matmul(self.H, x1) + np.matmul(self.D, u) + v1
                else:
                    z1 = np.matmul(self.H, x1) + v1
                z0 = np.matmul(self.H, self.x.reshape((-1, 1))) + v0 # + np.matmul(self.D, u)    This u is not known, so just ignore it, even in the fisrt case ? (^_^) ?

            # Assemble result
            if include_x0 and self.output_allowed:
                res = (np.concat((self.x.reshape((-1, 1)), x1), axis=1), np.concat((z0, z1), axis=1))
            elif include_x0:
                res = (np.concat((self.x.reshape((-1, 1)), x1), axis=1), None)
            elif self.output_allowed:
                res = (x1.flatten(), z1.flatten())
            else:
                res = (x1.flatten(), None)

            # Update state
            if update_state:
                self.x = x1.flatten()
            
        ## Multiple steps
        else:
            # Next states            
            x = np.zeros((self.n, k))

            if self.process_noise:
                if not self.w.is_state_dependent:
                    w = self.w.sample(k=k)
                    sample_during_run = False
                else:
                    sample_during_run = True
            else:
                w = np.zeros((self.n, k))
                sample_during_run = False

            if sample_during_run:
                if run_with_input:
                    x[:, 0] = (np.matmul(self.F, self.x.reshape((-1, 1))) + np.matmul(self.B, u[:, 0].reshape((-1, 1))) + self.w.sample(self.x).reshape((-1, 1))).flatten()
                    for i in np.arange(k-1):
                        x[:, i+1] = (np.matmul(self.F, x[:, i].reshape((-1, 1))) + np.matmul(self.B, u[:, i+1].reshape((-1, 1))) + self.w.sample(x[:, i]).reshape((-1, 1))).flatten()
                else:
                    x[:, 0] = (np.matmul(self.F, self.x.reshape((-1, 1))) + self.w.sample(self.x).reshape((-1, 1))).flatten()
                    for i in np.arange(k-1):
                        x[:, i+1] = np.matmul(self.F, x[:, i].reshape((-1, 1)) + self.w.sample(x[:, i]).reshape((-1, 1))).flatten()
            else:
                if run_with_input:
                    x[:, 0] = (np.matmul(self.F, self.x.reshape((-1, 1))) + np.matmul(self.B, u[:, 0].reshape((-1, 1))) + w[:, 0].reshape((-1, 1))).flatten()
                    for i in np.arange(k-1):
                        x[:, i+1] = (np.matmul(self.F, x[:, i].reshape((-1, 1))) + np.matmul(self.B, u[:, i+1].reshape((-1, 1))) + w[:, i+1].reshape((-1, 1))).flatten()
                else:
                    x[:, 0] = (np.matmul(self.F, self.x.reshape((-1, 1))) + w[:, 0].reshape((-1, 1))).flatten()
                    for i in np.arange(k-1):
                        x[:, i+1] = np.matmul(self.F, x[:, i].reshape((-1, 1)) + w[:, i+1].reshape((-1, 1))).flatten()

            # Next outputs
            if self.output_allowed:
                z = np.zeros((self.p, k))

                if self.observation_noise:
                    if self.v.is_state_dependent:
                        v0 = self.v.sample(self.x).reshape((-1, 1))
                        v = self.v.sample(x, k=k)
                    else:
                        v0 = self.v.sample().reshape((-1, 1))
                        v = self.v.sample(k=k)
                else:
                    v0 = np.zeros((self.p, 1))
                    v = np.zeros((self.n, k))
                
                if self.D_defined and run_with_input:
                    for i in np.arange(k):
                        z[:, i] = (np.matmul(self.H, x[:, i].reshape((-1, 1))) + np.matmul(self.D, u[:, i].reshape((-1, 1)))).flatten()
                else:
                    for i in np.arange(k):
                        z[:, i] = np.matmul(self.H, x[:, i].reshape((-1, 1))).flatten()
                z = z + v
                z0 = np.matmul(self.H, self.x.reshape((-1, 1))) + v0

            # Assemble result
            if include_x0 and self.output_allowed:
                res = (np.concat((self.x.reshape((-1, 1)), x), axis=1), np.concat((z0, z), axis=1))
            elif include_x0:
                res = (np.concat((self.x.reshape((-1, 1)), x), axis=1), None)
            elif self.output_allowed:
                res = (x, z)
            else:
                res = (x, None)
            
            # Update state
            if update_state:
                self.x = x[:, -1]

        return res

class ContinuousLinearSystem(_BaseLinearSystem):
    """Continuous linear dynamical system.
    
    Implementation of a dynamical system obeying the following 
    equations: 

        x' = F x(t) + B u(t) + w(t)
        z(t) = H x(t) + D u(t) + v(t)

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
        """To print a ContinuousLinearSystem"""

        res = "ContinuousLinearSystem:\nx'(t) = \n" + str(self.F) + " * x(t)"
        if self.input_allowed:
            res = res + " +\n" + str(self.B) + " * u(t)"
        if self.process_noise:
            res = res + " + w(t)"
        if self.output_allowed:
            res = res + "\n\nz(t) = \n" + str(self.H) + " * x(t)"
        if self.D_defined:
            res = res + " +\n" + str(self.D) + " * u(t)"
        if self.observation_noise:
            res = res + " + v(t)"
        if self.state_defined:
            res = res + "\n\nx = \n" + str(self.x.reshape((-1, 1)))
        return res

    def run(self, T, num=100, u=None, uarr=None, update_state=True):
        """Simulate the dynamical system.

        ### Parameters
        - T: float
        
            Time to simulate the continuous system for.
        
        - num: int (Optional)
        
            Number of equally spaced points in time that are evaluated.
            
        - u: None or callable (Optional)

            Inputs to the dynamical system, as a function of time.
            Default is None.

        - uarr: None or array (Optional)

            Inputs to the dynamical system, expressed as an array. 
            To simulate the system in a 'sample and hold' way.
            Overwrites u and num if not None.
            Array should be sufficiently finely sampled version of 
            desired input (last element never applied). 
            Default is None.

        - update_state: bool (Optional)

            Whether to set self.x to the end result of the simulation.
        
        ### Returns
        - res: tuple
            (t, x, z) where t is the time axis, x are the simulated states 
            and z the corresponding observations or None for a system without 
            observations. t, x and z are arrays of size (num, ), (n, num) 
            and (p, num), respectively.
        """

        # Check if state is defined
        if not self.state_defined:
            raise RuntimeError("Tried to run linear system but state x is not defined. The state can be defined using set_state() or during initialization.")
        
        # Check input arguments
        _checks.is_bool(update_state, "update_state")
        _checks.is_strict_pos_num(T, "T")
        _checks.is_strict_pos_int(num, "num")

        if not(uarr is None):
            _checks.is_mat(uarr, "uarr")      
            if uarr.shape[0] != self.m:
                raise ValueError(f"'uarr' contains column vectors of size {uarr.shape[0]}, but should have columns of size {self.m}.")
            u = _uarr2ut(uarr, T)
            num = uarr.shape[1]

        if u is None:
            run_with_input = False
        else:
            run_with_input = True
            if not self.input_allowed:
                raise RuntimeError("Tried to run linear system with input 'u' but B is not defined.")
            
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
            
            if ut.size != self.m:
                raise ValueError(f"'u' should give result of length {self.m} but result has length {ut.size} instead.")

        # See if you have to sample during the simulation, way slower :(
        if self.process_noise:
            sample_during_run = self.w.is_state_dependent
        else:
            sample_during_run = False

        ### State-dependent process noise
        if sample_during_run:
            # Initialize final results
            t = np.linspace(0, T, num=num)
            x = np.zeros((self.n, num))
            x[:, 0] = self.x

            # Sample noise at point in t and keep constant until next point in t
            for i in np.arange(num-1):
                t_eval_i = np.linspace(t[i], t[i+1], num=10)
                w_i = self.w.sample(x[:, i]).reshape((-1, 1))

                if run_with_input:
                    def f_ivp(t, x):
                        ut = u(t).reshape((-1, 1))
                        return (np.matmul(self.F, x.reshape((-1, 1))) + np.matmul(self.B, ut) + w_i).flatten()
                else:
                    def f_ivp(t, x):
                        return (np.matmul(self.F, x.reshape((-1, 1))) + w_i).flatten()

                # Solve initial value problem and unpack solution
                ivp_res_i = solve_ivp(f_ivp, (t[i], t[i+1]), x[:, i], t_eval=t_eval_i)
    
                if ivp_res_i.status == 0:
                    x[:, i+1] = ivp_res_i.y[:, -1]
                else:
                    raise RuntimeError("scipy.integrate.solve_ivp failed")


        ### No state-dependent process noise
        else:
            # Define initial value problem
            t_eval = np.linspace(0, T, num=num)

            if run_with_input:
                if self.process_noise:
                    w = self.w.sample(k=num) # can't generate noise in f_ivp cause than solver might not converge
                    def f_ivp(t, x):
                        ut = u(t).reshape((-1, 1))
                        wt = w[:, np.argmax(t_eval > t)].reshape((-1, 1))
                        return (np.matmul(self.F, x.reshape((-1, 1))) + np.matmul(self.B, ut) + wt).flatten()

                else:
                    def f_ivp(t, x):
                        ut = u(t).reshape((-1, 1))
                        return (np.matmul(self.F, x.reshape((-1, 1))) + np.matmul(self.B, ut)).flatten()
                
            else:
                if self.process_noise:
                    w = self.w.sample(k=num)
                    def f_ivp(t, x):
                        wt = w[:, np.argmax(t_eval > t)].reshape((-1, 1))
                        return (np.matmul(self.F, x.reshape((-1, 1))) + wt).flatten()
                else:
                    def f_ivp(t, x):
                        return np.matmul(self.F, x.reshape((-1, 1))).flatten()
            
            # Solve initial value problem and unpack solution
            ivp_res = solve_ivp(f_ivp, (0, T), self.x, t_eval=t_eval)

            if ivp_res.status == 0:
                t = ivp_res.t
                x = ivp_res.y
            else:
                raise RuntimeError("scipy.integrate.solve_ivp failed")
        
        # Calculate corresponding outputs
        if self.output_allowed:
            z = np.zeros((self.p, num))

            if self.D_defined and run_with_input:
                for i in np.arange(num):
                    z[:, i] = (np.matmul(self.H, x[:, i].reshape((-1, 1))) + np.matmul(self.D, u(t[i]).reshape((-1, 1)))).flatten()
            
            else:
                for i in np.arange(num):
                    z[:, i] = np.matmul(self.H, x[:, i].reshape((-1, 1))).flatten()
            
            if self.observation_noise:
                if self.v.is_state_dependent:
                    z = z + self.v.sample(x, k=num)
                else:
                    z = z + self.v.sample(k=num)
        else:
            z = None
            
        # Update state
        if update_state:
            self.x = x[:, -1]

        return (t, x, z)


#####################
# NONLINEAR SYSTEMS #
#####################

class _BaseNonlinearSystem(_BaseSystem):
    """Base class for nonlinear (continuous and discrete) systems."""

    def __init__(self, f, n, m=None, w=None, h=None, p=None, v=None, x0=None):
        super().__init__()

        # Handle f
        if not callable(f):
            raise TypeError("'f' should be a callable function.")
        f_argcount = f.__code__.co_argcount
        if f_argcount == 1:
            self.input_allowed = False
        elif f_argcount == 2:
            self.input_allowed = True
        else:
            raise ValueError(f"'f' should take 1 or 2 arguments (not counting *args and **kwargs) but it takes {f_argcount} instead.")
        self.f = f

        # Handle n
        _checks.is_strict_pos_int(n, "n")
        self.n = n

        # Handle m
        if (m is None) and self.input_allowed:
            raise TypeError("'m' can't be None if 'f' takes 2 arguments.")
        elif (m is None):
            self.m = None
        else:
            _checks.is_strict_pos_int(m, "m")
            self.m = m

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

        # Handle h
        if h is None:
            self.h = None
            self.p = None
            self.w = None
            self.output_allowed = False
            self.h_input_allowed = False
            self.observation_noise = False

        else:
            if not callable(h):
                raise TypeError("'h' should be either None or a callable function.")
            h_argcount = h.__code__.co_argcount
            if self.input_allowed:
                if h_argcount == 1:
                    self.h_input_allowed = False
                elif h_argcount == 2:
                    self.h_input_allowed = True
                else:
                    raise ValueError(f"'h' should take 1 or 2 arguments (not counting *args and **kwargs) but it takes {h_argcount} instead.")
            else:
                self.h_input_allowed = False
                if h_argcount != 1:
                    raise ValueError(f"'h' should take 1 argument (not counting *args and **kwargs) but it takes {h_argcount} instead.")
            self.h = h
            self.output_allowed = True
        
            # Handle p
            if p is None:
                raise TypeError("'p' is None but should be an integer if g is not None.")
            else:
                _checks.is_strict_pos_int(p, "p")
                self.p = p
            
            # Handle v
            if v is None:
                self.observation_noise = False
            elif not isinstance(v, _BaseNoise):
                raise TypeError(f"'v' should be None or a noise object, but is of type {type(v)} instead.")
            else:
                if v.n != self.p:
                    raise ValueError(f"'v' should generate samples of size {self.p}, but gives {v.n} instead.")
                self.observation_noise = True
            self.v = v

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
        
        # Check that f and h accept and return arrays of the right size
        x_dummy = np.zeros(self.n)
        if self.input_allowed:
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
        
        if self.output_allowed:
            if self.h_input_allowed:
                try:
                    z0_dummy = self.h(x_dummy, u_dummy)
                except:
                    raise ValueError(f"'h' should take 1D numpy arrays of size {self.n} and {self.m} as first and second argument.")
            else:
                try:
                    z0_dummy = self.h(x_dummy)
                except:
                    raise ValueError(f"'h' should take a 1D numpy array of size {self.n} as its argument.")
            _checks.is_vec(z0_dummy, "return value of h")
            if z0_dummy.size != self.p:
                raise ValueError(f"'h' should return a 1D numpy of size {self.p} but returns array of size{x1_dummy.size} instead.")

        return
    
class DiscreteNonlinearSystem(_BaseNonlinearSystem):
    """Discrete nonlinear dynamical system.
    
    Implementation of a dynamical system obeying the following 
    equations: 

        x_k = f(x_k-1, u_k-1) + w_k-1
        z_k = h(x_k, u_k) + v_k

    This system can be simulated. 

    ### Parameters
    - f: callable

        Function representing the state-transition model. 
        Should take one or two arguments, being the state and 
        possibly an input. Should return an updated state 
        of size n.
    
    - n: int

        Dimension of the state space.

    - m: None or int (Optional)

        Size of the input vectors.
    
    - w: None or noise object (Optional)

        Process noise generating samples of size n.
    
    - h: None or callable (Optional)

        Function representing the observation model. 
        Should take one or two arguments, being the state and 
        possibly an input. Should return an observation 
        of size p.
    
    - p: None or int (Optional)

        Size of the observation vectors.
    
    - v: None or noise object (Optional)
    
        Observation noise generating samples of size p.

    - x0: None or array (Optional)

        Vector (n, ) giving initial state of the system. 
        Default is None.
    
    ### Attributes
    - state_defined: bool

        Whether the system has an (initial) state.

    - input_allowed: bool

        Whether the system takes control inputs.
    
    - process_noise: bool

        Whether process noise is added to the system.

    - output_allowed: bool

        Whether the system returns observations.

    - h_input_allowed: bool

        Whether h accepts an input vector.

    - observation_noise: bool

        Whether observation noise is added to the system.
    """
    
    def __str__(self):
        """To print a DiscreteNonlinearSystem"""

        res = "DiscreteNonlinearSystem:\nx_k = f(x_k-1"
        if self.input_allowed:
            res = res + ", u_k-1"
        res = res + ")"
        if self.process_noise:
            res = res + " + w_k-1"

        if self.output_allowed:
            res = res + "\ny_k = h(x_k"
            if self.h_input_allowed:
                res = res + ", u_k"
            res = res + ")"
            if self.observation_noise:
                res = res + " + v_k"
        
        if self.state_defined:
            res = res + "\nx = \n" + str(self.x.reshape((-1, 1)))
        return res
    
    def run(self, k=1, u=None, update_state=True, include_x0=False):
        """Simulate the dynamical system.
        
        ### Parameters
        - k: int (Optional)
        
            Amount of steps of the discrete system to simulate.
            
        - u: None or array (Optional)

            Inputs to the dynamical system, of size (m, q). 
            'q' overwrites 'k' if u is not None.
            Default is None.

        - update_state: bool (Optional)

            Whether to set self.x to the end result of the simulation.
        
        - include_x0: bool (Optional)

            Whether to include the initial state in the output.
        
        ### Returns
        - res: tuple
            (x, z) where x are the simulated states and z the corresponding 
            observations or None for a system without observations. 
            x and z are arrays of size n and p if a=1, and of 
            size (n, a) and (p, a) if a>1, where a is the number of inputs 
            or steps, plus one if include_x0 is True.
        """
        
        # Check if state is defined
        if not self.state_defined:
            raise RuntimeError("Tried to run nonlinear system but state x is not defined. The state can be defined using set_state() or during initialization.")
        
        # Check input arguments
        _checks.is_bool(update_state, "update_state")
        _checks.is_bool(include_x0, "last_state")

        if u is None:
            run_with_input = False
            if self.input_allowed:
                raise RuntimeError("Tried to run nonlinear system without input 'u' but system is defined as x_k+1 = f(x_k, u_k).")
            _checks.is_strict_pos_int(k, 'k')
        else:
            run_with_input = True
            if not self.input_allowed:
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
            if self.process_noise:
                if self.w.is_state_dependent:
                    w0 = self.w.sample(self.x)
                else:
                    w0 = self.w.sample()
            else:
                w0 = np.zeros(self.n)

            if run_with_input:
                x1 = self.f(self.x, u[:, 0]) + w0
            else:
                x1 = self.f(self.x) + w0
            
            # Next output
            if self.output_allowed:
                if self.observation_noise:
                    if self.v.is_state_dependent:
                        v0 = self.v.sample(self.x)
                        v1 = self.v.sample(x1)
                    else:
                        v0 = self.v.sample()
                        v1 = self.v.sample()
                else:
                    v0 = np.zeros(self.p)
                    v1 = np.zeros(self.p)

                if self.h_input_allowed and run_with_input:
                    z0 = self.h(self.x, np.zeros(self.m)) + v0 # This u is not known, so just ignore it, even in the fisrt case ? (^_^) ?
                    z1 = self.h(x1, u[:, 0]) + v1
                else:
                    z0 = self.h(self.x) + v0
                    z1 = self.h(x1) + v1

            # Assemble result
            if include_x0 and self.output_allowed:
                res = (np.concat((self.x.reshape((-1, 1)), x1.reshape((-1, 1))), axis=1), np.concat((z0.reshape((-1, 1)), z1.reshape((-1, 1))), axis=1))
            elif include_x0:
                res = (np.concat((self.x.reshape((-1, 1)), x1.reshape((-1, 1))), axis=1), None)
            elif self.output_allowed:
                res = (x1, z1)
            else:
                res = (x1, None)

            # Update state
            if update_state:
                self.x = x1
            
        ## Multiple steps
        else:
            # Next states            
            x = np.zeros((self.n, k))

            if self.process_noise:
                if not self.w.is_state_dependent:
                    w = self.w.sample(k=k)
                    sample_during_run = False
                else:
                    sample_during_run = True
            else:
                w = np.zeros((self.n, k))
                sample_during_run = False

            if sample_during_run:
                if run_with_input:
                    x[:, 0] = self.f(self.x, u[:, 0]) + self.w.sample(self.x)
                    for i in np.arange(k-1):
                        x[:, i+1] = self.f(x[:, i], u[:, i+1]) + self.w.sample(x[:, i])
                else:
                    x[:, 0] = self.f(self.x) + self.w.sample(self.x)
                    for i in np.arange(k-1):
                        x[:, i+1] = self.f(x[:, i]) + self.w.sample(x[:, i])
            else:
                if run_with_input:
                    x[:, 0] = self.f(self.x, u[:, 0]) + w[:, 0]
                    for i in np.arange(k-1):
                        x[:, i+1] = self.f(x[:, i], u[:, i+1]) + w[:, i+1]
                else:
                    x[:, 0] = self.f(self.x) + w[:, 0]
                    for i in np.arange(k-1):
                        x[:, i+1] = self.f(x[:, i]) + w[:, i+1]

            # Next outputs
            if self.output_allowed:
                z = np.zeros((self.p, k))

                if self.observation_noise:
                    if self.v.is_state_dependent:
                        v0 = self.v.sample(self.x)
                        v = self.v.sample(x, k=k)
                    else:
                        v0 = self.v.sample()
                        v = self.v.sample(k=k)
                else:
                    v0 = np.zeros((self.p, 1))
                    v = np.zeros((self.n, k))
                
                if self.h_input_allowed and run_with_input:
                    z0 = self.h(self.x, np.zeros(self.m)) + v0
                    for i in np.arange(k):
                        z[:, i] = self.h(x[:, i], u[:, i])
                else:
                    z0 = self.h(self.x) + v0
                    for i in np.arange(k):
                        z[:, i] = self.h(x[:, i])
                z = z + v

            # Assemble result
            if include_x0 and self.output_allowed:
                res = (np.concat((self.x.reshape((-1, 1)), x), axis=1), np.concat((z0.reshape((-1, 1)), z), axis=1))
            elif include_x0:
                res = (np.concat((self.x.reshape((-1, 1)), x), axis=1), None)
            elif self.output_allowed:
                res = (x, z)
            else:
                res = (x, None)
            
            # Update state
            if update_state:
                self.x = x[:, -1]

        return res

class ContinuousNonlinearSystem(_BaseNonlinearSystem):
    """Continuous nonlinear dynamical system.
    
    Implementation of a dynamical system obeying the following 
    equations: 

        x' = f(x(t), u(t)) + w(t)
        z(t) = h(x(t), u(t)) + v(t)

    This system can be simulated. 

    ### Parameters
    - f: callable

        Function representing the state-transition model. 
        Should take one or two arguments, being the state and 
        possibly an input. Should return an updated state 
        of size n.
    
    - n: int

        Dimension of the state space.

    - m: None or int (Optional)

        Size of the input vectors.
    
    - w: None or noise object (Optional)

        Process noise generating samples of size n.
    
    - h: None or callable (Optional)

        Function representing the observation model. 
        Should take one or two arguments, being the state and 
        possibly an input. Should return an observation 
        of size p.
    
    - p: None or int (Optional)

        Size of the observation vectors.
    
    - v: None or noise object (Optional)
    
        Observation noise generating samples of size p.

    - x0: None or array (Optional)

        Vector (n, ) giving initial state of the system. 
        Default is None.
    
    ### Attributes
    - state_defined: bool

        Whether the system has an (initial) state.

    - input_allowed: bool

        Whether the system takes control inputs.
    
    - process_noise: bool

        Whether process noise is added to the system.

    - output_allowed: bool

        Whether the system returns observations.

    - h_input_allowed: bool

        Whether h accepts an input vector.

    - observation_noise: bool

        Whether observation noise is added to the system.
    """
    
    def __str__(self):
        """To print a ContinuousNonlinearSystem"""

        res = "ContinuousNonlinearSystem:\nx'(t) = f(x(t)"
        if self.input_allowed:
            res = res + ", u(t)"
        res = res + ")"
        if self.process_noise:
            res = res + " + w(t)"

        if self.output_allowed:
            res = res + "\nz(t) = h(x(t)"
            if self.h_input_allowed:
                res = res + ", u(t)"
            res = res + ")"
            if self.observation_noise:
                res = res + " + v(t)"
        
        if self.state_defined:
            res = res + "\nx = \n" + str(self.x.reshape((-1, 1)))

        return res

    def run(self, T, num=100, u=None, uarr=None, update_state=True):
        """Simulate the dynamical system.
        
        ### Parameters
        - T: float
        
            Time to simulate the continuous system for.
        
        - num: int (Optional)
        
            Number of equally spaced points in time that are evaluated.
            
        - u: None or callable (Optional)

            Inputs to the dynamical system, as a function of time.
            Default is None.
        
        - uarr: None or array (Optional)
        
            Inputs to the dynamical system, expressed as an array. 
            To simulate the system in a 'sample and hold' way.
            Overwrites u and num if not None.
            Array should be sufficiently finely sampled version of 
            desired input (last element never applied). 
            Default is None.

        - update_state: bool (Optional)

            Whether to set self.x to the end result of the simulation.
        
        ### Returns
        - res: tuple
            (t, x, z) where t is the time axis, x are the simulated states 
            and z the corresponding observations or None for a system without 
            observations. t, x and z are arrays of size (num, ), (n, num) 
            and (p, num), respectively.
        """

        # Check if state is defined
        if not self.state_defined:
            raise RuntimeError("Tried to run nonlinear system but state x is not defined. The state can be defined using set_state() or during initialization.")
        
        # Check input arguments
        _checks.is_bool(update_state, "update_state")
        _checks.is_strict_pos_num(T, "T")
        _checks.is_strict_pos_int(num, "num")

        if not(uarr is None):
            _checks.is_mat(uarr, "uarr")      
            if uarr.shape[0] != self.m:
                raise ValueError(f"'uarr' contains column vectors of size {uarr.shape[0]}, but should have columns of size {self.m}.")
            u = _uarr2ut(uarr, T)
            num = uarr.shape[1]

        if u is None:
            run_with_input = False
        else:
            run_with_input = True
            if not self.input_allowed:
                raise RuntimeError("Tried to run linear system with input 'u' but B is not defined.")
            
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
            
            if ut.size != self.m:
                raise ValueError(f"'u' should give result of length {self.m} but result has length {ut.size} instead.")

        # See if you have to sample during the simulation, way slower :(
        if self.process_noise:
            sample_during_run = self.w.is_state_dependent
        else:
            sample_during_run = False

        ### State-dependent process noise
        if sample_during_run:
            # Initialize final results
            t = np.linspace(0, T, num=num)
            x = np.zeros((self.n, num))
            x[:, 0] = self.x

            # Sample noise at point in t and keep constant until next point in t
            for i in np.arange(num-1):
                t_eval_i = np.linspace(t[i], t[i+1], num=10)
                w_i = self.w.sample(x[:, i])

                if run_with_input:
                    def f_ivp(t, x):
                        ut = u(t)
                        return (self.f(x, ut) + w_i)
                else:
                    def f_ivp(t, x):
                        return (self.f(x) + w_i)

                # Solve initial value problem and unpack solution
                ivp_res_i = solve_ivp(f_ivp, (t[i], t[i+1]), x[:, i], t_eval=t_eval_i)
    
                if ivp_res_i.status == 0:
                    x[:, i+1] = ivp_res_i.y[:, -1]
                else:
                    raise RuntimeError("scipy.integrate.solve_ivp failed")

        ### No state-dependent process noise
        else:
            # Define initial value problem
            t_eval = np.linspace(0, T, num=num)

            if run_with_input:
                if self.process_noise:
                    w = self.w.sample(k=num) # can't generate noise in f_ivp cause than solver might not converge
                    def f_ivp(t, x):
                        ut = u(t)
                        wt = w[:, np.argmax(t_eval > t)]
                        return (self.f(x, ut) + wt)

                else:
                    def f_ivp(t, x):
                        ut = u(t)
                        return self.f(x, ut)
                
            else:
                if self.process_noise:
                    w = self.w.sample(k=num)
                    def f_ivp(t, x):
                        wt = w[:, np.argmax(t_eval > t)]
                        return (self.f(x) + wt)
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
        if self.output_allowed:
            z = np.zeros((self.p, num))

            if self.h_input_allowed and run_with_input:
                for i in np.arange(num):
                    z[:, i] = self.h(x[:, i], u(t[i]))
            
            else:
                for i in np.arange(num):
                    z[:, i] = self.h(x[:, i])
            
            if self.observation_noise:
                if self.v.is_state_dependent:
                    z = z + self.v.sample(x, k=num)
                else:
                    z = z + self.v.sample(k=num)
        else:
            z = None
            
        # Update state
        if update_state:
            self.x = x[:, -1]

        return (t, x, z)

