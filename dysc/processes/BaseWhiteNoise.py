import numpy as np

from .BaseNoise import BaseNoise
from ..utils import checks

class BaseWhiteNoise(BaseNoise):
    """A base class for all white noise processes. Relies on 
    np.random.default_rng(). Provides the reset() method.
    """

    def __init__(self, n: int = 1, seed: int | None = None):
        # _BaseNoise to assign sample array size
        super().__init__(n=n)

        # Input checking
        if not(seed is None):
            checks.is_int(seed, "seed")
        self.seed = seed
        self.rng = np.random.default_rng(seed=seed)

        return

    def reset(self, new_seed: int | None = None):
        """Reset the random number generator.

        ### Parameters
        - new_seed: None or int (Optional)
        
            If None, reset to original seed, else reset to new_seed.
            Default is None.
        """

        if not(new_seed is None):
            checks.is_int(new_seed, "new_seed")
            self.seed = new_seed

        self.rng = np.random.default_rng(seed=self.seed)

        return
