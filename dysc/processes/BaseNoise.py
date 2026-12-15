from ..utils import checks


class BaseNoise():
    """A base class to enable type checking for noise in general.
    All noise has samples of a specified size n and the attribute 
    is_state_dependent is set to False by default. All child 
    classes should provide a method named sample. The sampling 
    method should take only one argument if is_state_dependent is 
    False, namely the number of samples k. If is_state_dependent is 
    True, it should take the state(s) as a second argument.
    """

    def __init__(self, n: int = 1):
        checks.is_strict_pos_int(n, "n")
        self.n = n
        self.is_state_dependent = False
        return