import numpy as np

from ._BaseLinearSystem import _BaseLinearSystem
from ..utils import checks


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
            raise RuntimeError("Tried to run linear system but state x is not defined. The state can be defined using set_state() or during initialization.")
        
        # Check input arguments
        checks.is_bool(update_state, "update_state")
        checks.is_bool(include_x0, "include_x0")

        if u is None:
            run_with_input = False
            checks.is_strict_pos_int(k, 'k')
        else:
            run_with_input = True
            if not self.input_allowed:
                raise RuntimeError("Tried to run linear system with input 'u' but matrix B is not defined.")
            
            try:
                checks.is_vec(u, "u")
                u = u.reshape((-1, 1))
            except(ValueError):
                checks.is_mat(u, "u")
            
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

    # For documentation purposes
    get_state = _BaseLinearSystem.get_state

    set_state = _BaseLinearSystem.set_state