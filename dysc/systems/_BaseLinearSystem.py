import numpy as np

from .BaseSystem import BaseSystem
from ..utils import checks
from ..processes import BaseNoise


class _BaseLinearSystem(BaseSystem):
    """Base class for linear (continuous and discrete) systems."""

    def __init__(self, 
                 F: np.ndarray, 
                 B: np.ndarray | None = None, 
                 w: BaseNoise | None = None, 
                 H: np.ndarray | None = None, 
                 D: np.ndarray | None = None, 
                 v: BaseNoise | None = None, 
                 x0: np.ndarray |None = None):
        
        super().__init__()

        # Handle F
        checks.is_square_mat(F, "F")
        self.F = F
        self.n = F.shape[0]

        # Handle B
        if B is None:
            self.B = None
            self.D = None
            self.m = 0
            self.input_allowed = False
        else:
            checks.is_mat(B, "B")
            self.B = B
            self.m = B.shape[1]
            self.input_allowed = True

        # Handle w
        if w is None:
            self.process_noise = False
        elif not isinstance(w, BaseNoise):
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
            checks.is_mat(H, "H")
            self.H = H
            self.p = H.shape[0]
            self.output_allowed = True

            # Handle D
            if self.input_allowed and not (D is None):
                checks.is_mat(D, "D")
                self.D = D
                self.D_defined = True
            else:
                self.D = None
                self.D_defined = False

            # Handle v
            if v is None:
                self.observation_noise = False
            elif not isinstance(v, BaseNoise):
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
            checks.is_vec(x0, 'x0')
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
