from collections.abc import Callable

import numpy as np

from .BaseSystem import BaseSystem
from ..utils import checks
from ..processes import BaseNoise


class _BaseNonlinearSystem(BaseSystem):
    """Base class for nonlinear (continuous and discrete) systems."""

    def __init__(self, 
                 f: Callable, 
                 n: int, 
                 m: int | None = None, 
                 w: BaseNoise | None = None, 
                 h: Callable | None = None, 
                 p: int | None = None, 
                 v: BaseNoise | None = None, 
                 x0: np.ndarray | None = None):
        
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
        checks.is_strict_pos_int(n, "n")
        self.n = n

        # Handle m
        if (m is None) and self.input_allowed:
            raise TypeError("'m' can't be None if 'f' takes 2 arguments.")
        elif (m is None):
            self.m = None
        else:
            checks.is_strict_pos_int(m, "m")
            self.m = m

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
                checks.is_strict_pos_int(p, "p")
                self.p = p
            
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
        checks.is_vec(x1_dummy, "return value of f")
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
            checks.is_vec(z0_dummy, "return value of h")
            if z0_dummy.size != self.p:
                raise ValueError(f"'h' should return a 1D numpy of size {self.p} but returns array of size{x1_dummy.size} instead.")

        return
 