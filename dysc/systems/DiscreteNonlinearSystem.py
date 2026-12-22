import numpy as np

from ._BaseNonlinearSystem import _BaseNonlinearSystem
from ..utils import checks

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
    
    def run(self, 
            k: int = 1, 
            u: np.ndarray | None = None, 
            update_state: bool = True, 
            include_x0: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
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
        checks.is_bool(update_state, "update_state")
        checks.is_bool(include_x0, "last_state")

        if u is None:
            run_with_input = False
            if self.input_allowed:
                raise RuntimeError("Tried to run nonlinear system without input 'u' but system is defined as x_k+1 = f(x_k, u_k).")
            checks.is_strict_pos_int(k, 'k')
        else:
            run_with_input = True
            if not self.input_allowed:
                raise RuntimeError("Tried to run nonlinear system with input 'u' but system is defined as x_k+1 = f(x_k).")
            
            try:
                checks.is_vec(u, "u")
                u = u.reshape((-1, 1))
            except(ValueError):
                checks.is_mat(u, "u")
            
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

    # For documentation purposes
    get_state = _BaseNonlinearSystem.get_state

    set_state = _BaseNonlinearSystem.set_state