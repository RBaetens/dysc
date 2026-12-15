import numpy as np

from ..utils import checks


class BaseSystem():
    """Most fundamental base class for dynamical systems.
    Provides the get_state() and set_state() methods.
    """

    def __init__(self):
        return

    def get_state(self) -> np.ndarray:
        """Get the state of the system.
        
        ### Returns
            - self.x: array

                1D numpy array of size n.
        """
        return self.x

    def set_state(self, x: np.ndarray):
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
            checks.is_vec_n(x, self.n, "x")
            self.x = x
            self.state_defined = True
        return
 