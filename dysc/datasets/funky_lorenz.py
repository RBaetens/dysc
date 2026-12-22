import numpy as np

from ..processes import StationaryGaussianWhiteNoise, StationaryUniformWhiteNoise
from ..systems import ContinuousNonlinearSystem


# Constants
_sigma = 10
_rho = 28
_beta = 8/3

np.random.seed(73)
_interaction_mat_spl3 = ((np.random.rand(15, 15)-0.5)/4) * (np.random.rand(15, 15) < 0.2)
_interaction_mat_spl3[[0, 1, 5, 6, 10, 11], :] = 0
_interaction_mat_spl3[:, [0, 1, 5, 6, 10, 11]] = 0

# Classic _lorenz system
def _lorenz(x):
    x_lor, y, z = x[0], x[1], x[2]
    res = np.array([_sigma*(y-x_lor), x_lor*(_rho-z)-y, x_lor*y-_beta*z])
    return res

# Mathematical pendulum
def _pendulum(x):
    return np.array([x[1], -np.sin(x[0])])

# _lorenz system where independent pendulum influences frequency of oscillations in the _lorenz system
def _pendulum_lorenz(x):
    x_pen = _pendulum(x[:2])
    x_lor = _lorenz(x[2:])
    A = np.eye(3)*(1-x_pen[0])
    x_lor = np.matmul(A, x_lor)
    return np.concatenate((x_pen, x_lor))

# Multiple independent pendulum-_lorenz systems
def _stacked_pendulum_lorenz(x):
    res = []
    for sub_state in x.reshape((-1, 5)):
        res.append(_pendulum_lorenz(sub_state))
    return np.concatenate(res)

# 3 linearly coupled _lorenz systems, each with its frequency influenced by an indpendent pendulum
def _stacked_pendulum_lorenz_3(x):
    x = _stacked_pendulum_lorenz(x)
    A = np.eye(15) + _interaction_mat_spl3
    x = np.matmul(A, x)
    return x

# Observation function
_p = 18
def _h(x):
    x_obs = np.concatenate((x[2:5], x[7:10])) # observations will be statically related to 6 elements of the state

    y_p0 = np.sin(x_obs/10)
    y_p1 = np.log(np.abs(x_obs) + 0.5)
    y_p2 = np.power(x_obs, 2)

    y_0 = np.roll(y_p0, 1) * y_p0
    y_1 = np.roll(y_p1, 2) * y_p1
    y_2 = np.roll(y_p2, 3) * y_p2

    return np.concatenate((y_0, y_1, y_2))

# Process noise
_mu = np.zeros(15)
_var = np.ones(15)*10
_var[0:2] = 0
_var[5:7] = 0
_var[10:12] = 0
_cov = np.diag(_var)
_w = StationaryGaussianWhiteNoise(n=15, mu=_mu, cov=_cov, seed=37)

# Observation noise
_mu = np.zeros(_p)
_var = np.concatenate((np.ones(6)*0.1**2, np.ones(6)*0.5**2, np.ones(6)*1000**2))
_cov = np.diag(_var)
_v = StationaryGaussianWhiteNoise(n=18, mu=_mu, cov=_cov, seed=5318008)

# Define system
_funky_system = ContinuousNonlinearSystem(_stacked_pendulum_lorenz_3, 15, w=_w, h=_h, p=_p, v=_v)

# Settings to set size of simulated data
_nsims = 20
_npts_sim = 1001
_T_sim = 10

# Generate initial states
_initial_state_distribution = StationaryUniformWhiteNoise(n=15, 
                                                         low=np.array([0.5, 0, -10, -10, -10]*3), 
                                                         high=np.array([1, 0.5, 10, 10, 10]*3), 
                                                         seed=1414)
_initial_states = _initial_state_distribution.sample(_nsims)

def load_funky_lorenz(print_description: bool = False) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load the funky_lorenz dataset. This gives data of a simulated 
    dynamical system that resembles the _lorenz system, but hidden 
    dynamics and noise make it behave more unpredictably still. 

    ### Parameters
    - print_description: bool (Optional)

        If True, print some info about the dataset. Default is False.

    ### Returns
    - sim_results: list

        A list of 20 simulation results of the funky_lorenz system 
        starting from different initial conditions. Each result is 
        a tuple containing three numpy arrays of shapes (1001, ), 
        (1001, 3), (1001, 18) corresponding to time, state variables, 
        and measurements/observations/features respectively.
    """

    sim_results = []
    for i in np.arange(_nsims):
        _funky_system.set_state(_initial_states[:, i])
        sim_res_i = _funky_system.run(_T_sim, num=_npts_sim, update_state=False)
        sim_results.append(sim_res_i)

    return sim_results