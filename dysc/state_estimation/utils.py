import numpy as np


def _truncate_state(x, low, high):
    """To handle periodic variables in the state.
    Will not work if multiple periods are crossed in 
    one iteration.
    """

    period = high-low
    x = np.where(x < low, x + period, x)
    x = np.where(x > high, x - period, x)

    return x

def _untruncate_observation(z, x, low, high):
    """To handle observations of periodic variables 
    in the state. Will not work if multiple periods 
    are crossed in one iteration.
    """

    period = high-low
    diff = z-x
    z = np.where(diff > 0.5*period, z - period, z)
    z = np.where(diff < -0.5*period, z + period, z)

    return z