import numpy as np
from sklearn.base import BaseEstimator

# Numbers
def is_num(var, name):
    if not(isinstance(var, int) or isinstance(var, float) or isinstance(var, np.number)):
        raise TypeError(f"'{name}' should be of a number type, but is of type {type(var)} instead.")
    return

def is_pos_num(var, name):
    is_num(var, name)
    if var < 0:
        raise ValueError(f"'{name}' should be positive.")
    return

def is_strict_pos_num(var, name):
    is_num(var, name)
    if var <= 0:
        raise ValueError(f"'{name}' should be strictly positive.")
    return

def is_int(var, name):
    if not(isinstance(var, int) or isinstance(var, np.integer)):
        raise TypeError(f"'{name}' should be of an integer type, but is of type {type(var)} instead.")
    return

def is_pos_int(var, name):
    is_int(var, name)
    if var < 0:
        raise ValueError(f"'{name}' should be positive.")
    return

def is_strict_pos_int(var, name):
    is_int(var, name)
    if var <= 0:
        raise ValueError(f"'{name}' should be strictly positive.")
    return

def is_bool(var, name):
    if not(isinstance(var, bool) or isinstance(var, np.bool)):
        raise TypeError(f"'{name}' should be of a boolean type, but is of type {type(var)} instead.")
    return

# Matrices and vectors
def is_mat(mat, name):
    if not isinstance(mat, np.ndarray):
        raise TypeError(f"'{name}' should be of type numpy.ndarray, but is of type {type(mat)} instead.")
    if len(mat.shape) != 2:
        raise ValueError(f"'{name}' should be 2-dimensional, but is of shape {mat.shape} instead.")
    if not isinstance(mat[0, 0], np.number):
        raise TypeError(f"Elements of '{name}' should be numerical numpy scalars, but are of type {type(mat[0, 0])} instead.")
    return

def is_square_mat(mat, name):
    is_mat(mat, name)
    if mat.shape[0] != mat.shape[1]:
        raise ValueError(f"'{name}' should be square, but is of shape {mat.shape} instead.")
    return

def is_square_mat_n(mat, n, name):
    is_square_mat(mat, name)
    if mat.shape[0] != n:
        raise ValueError(f"'{name}' should be of shape ({n}, {n}), but is of shape {mat.shape} instead.")
    return

def is_cov_mat(mat, name):
    is_square_mat(mat, name)
    if not np.all(np.linalg.eigvals(mat) >= 0):
        raise ValueError(f"'{name}' should be positive semi-definite.")
    return

def is_cov_mat_n(mat, n, name):
    is_square_mat_n(mat, n, name)
    if not np.all(np.linalg.eigvals(mat) >= 0):
        raise ValueError(f"'{name}' should be positive semi-definite.")
    return

def is_vec(vec, name):
    if not isinstance(vec, np.ndarray):
        raise TypeError(f"'{name}' should be of type numpy.ndarray, but is of type {type(vec)} instead.")
    if len(vec.shape) != 1:
        raise ValueError(f"'{name}' should be 1-dimensional, but is of shape {vec.shape} instead.")
    if not isinstance(vec[0], np.number):
        raise TypeError(f"Elements of '{name}' should be numerical numpy scalars, but are of type {type(vec[0])} instead.")
    return

def is_vec_n(vec, n, name):
    is_vec(vec, name)
    if vec.size != n:
        raise ValueError(f"'{name}' should be of size {n}, but is of size {vec.size} instead.")
    return

# Arrays of matrices and vectors
def is_mat_arr(arr, name):
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"'{name}' should be of type numpy.ndarray, but is of type {type(arr)} instead.")
    if len(arr.shape) != 3:
        raise ValueError(f"'{name}' should be 3-dimensional, but is of shape {arr.shape} instead.")
    if not isinstance(arr[0, 0, 0], np.number):
        raise TypeError(f"Elements of '{name}' should be numerical numpy scalars, but are of type {type(arr[0, 0, 0])} instead.")
    return

def is_square_mat_arr(arr, name):
    is_mat_arr(arr, name)
    if arr.shape[1] != arr.shape[2]:
        raise ValueError(f"Elements along axis 0 of '{name}' should be square matrices, but are of shape {arr[0].shape} instead.")
    return

# Array-likes of specified size
def is_arr_like_size(arr, name, size):
    if not(isinstance(arr, np.ndarray) or isinstance(arr, list) or isinstance(arr, tuple)):
        raise TypeError(f"'{name}' should be of type numpy.ndarray, list or tuple but is of type {type(arr)} instead.")
    if len(arr) != size:
        raise ValueError(f"'{name}' should have length {size} but is of length {len(arr)} instead.")
    return

# Estimators
def is_fit_predict_estimator(estimator, name):
    if not isinstance(estimator, BaseEstimator):
        raise TypeError(f"{name} should be of type BaseEstimator but is of type {type(estimator)} instead.")
    try:
        getattr(estimator, "fit")
    except:
        raise ValueError(f"{name} does not have a fit() method.")
    try:
        getattr(estimator, "predict")
    except:
        raise ValueError(f"{name} does not have a predict() method.")