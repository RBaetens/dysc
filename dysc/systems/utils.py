import numpy as np


def _uarr2ut(uarr, T):
    """Convert an input array to a function of time, 
    defined on the interval [0, T]. To enable 'sample and hold' 
    simulation of the continuous systems"""

    t_axis = np.linspace(0, T, num=uarr.shape[1])
    def ut(t):
        return uarr[:, np.argmax(t_axis>t)]
    
    return ut