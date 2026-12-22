from . import utils

from . import processes
from .processes import BaseNoise
from .processes import BaseWhiteNoise
from .processes import StationaryGaussianWhiteNoise
from .processes import StationaryUniformWhiteNoise
from .processes import ShotNoise
from .processes import StateDependentGaussianWhiteNoise

from . import systems
from .systems import BaseSystem
from .systems import DiscreteLinearSystem
from .systems import ContinuousLinearSystem
from .systems import DiscreteNonlinearSystem
from .systems import ContinuousNonlinearSystem

from . import state_estimation
from .state_estimation import BaseKalmanFilter
from .state_estimation import DiscreteRegularKalmanFilter
from .state_estimation import ContinuousRegularKalmanFilter
from .state_estimation import DiscreteExtendedKalmanFilter
from .state_estimation import ContinuousExtendedKalmanFilter

from . import error_models
from .error_models import KnnErrors

from . import horizon
from .horizon import HorizonEstimator
from .horizon import apply_shift
from .horizon import cross_val_predict_horizon

from . import datasets
from .datasets import load_funky_lorenz

__doc__ = """This package provides tools to analyze, simulate and design **dy**namical **s**ystems and **c**ontrol. 
It also offers a number of machine learning models inspired by established algorithms from control theory."""