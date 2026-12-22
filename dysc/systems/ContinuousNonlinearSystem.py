from collections.abc import Callable

import numpy as np
from scipy.integrate import solve_ivp

from ._utils import _uarr2ut
from ._BaseNonlinearSystem import _BaseNonlinearSystem
from ..utils import checks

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

    def run(self, 
            T: float | int, 
            num: int = 100, 
            u: Callable | None = None, 
            uarr: np.ndarray | None = None, 
            update_state: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        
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
        checks.is_bool(update_state, "update_state")
        checks.is_strict_pos_num(T, "T")
        checks.is_strict_pos_int(num, "num")

        if not(uarr is None):
            checks.is_mat(uarr, "uarr")      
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
                checks.is_vec(ut, "output of u")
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

    # For documentation purposes
    get_state = _BaseNonlinearSystem.get_state

    set_state = _BaseNonlinearSystem.set_state