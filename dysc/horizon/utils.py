import numpy as np

from ..utils import checks


##################
# INPUT CHECKING #
##################

def _check_Xy(X, y):
    checks.is_mat(X, "X")
    checks.is_mat(y, "y")

    n_pts, _ = X.shape
    n_pts_y, _ = y.shape
    if n_pts != n_pts_y:
        raise ValueError(f"X and y must have equal amount of rows, but are of shapes {X.shape} and {y.shape}, respectively.")
    
    return


###############################
# DATA MANIPULATION FUNCTIONS #
###############################

def apply_shift(X: np.ndarray, y: np.ndarray, shift: int) -> tuple[np.ndarray, np.ndarray]:
    """Apply a shift to targets and features. Enables 
    predicting past, present and future targets.

    ### Parameters
    - X: np.ndarray

        2D np.ndarray where the columns are the features and the rows 
        are the samples. Should be ordered chronologically and have 
        a constant sampling time. 
    
    - y: array
    
        2D np.ndarray where the columns are the targets and the rows 
        are the samples. Should be ordered chronologically and have 
        a constant sampling time. 
    
    - shift: int

        The shift to apply. Negative values result in data that allows 
        predicting the past, positive in data that allows predicting 
        the future. Outputs are shift rows shorter than the input.
    
    ### Returns
    - X_trim: array

        Shifted and trimmed copy of X.

    - y_trim: array

        Shifted and trimmed copy of y.
    """

    # Checks
    _check_Xy(X, y)

    checks.is_int(shift, "shift")
    if np.abs(shift) >= X.shape[0]:
        raise ValueError(f"The absolute value of shift ({np.abs(shift)}) should be smaller than the number of samples ({X.shape[0]}).")

    # Actually apply shift to targets, sign change so that past is negative and future is positive
    shift = -shift 
    y_shift = np.roll(y, shift=shift, axis=0)
    
    # Trim targets and features accordingly
    if shift == 0:
        y_trim = y_shift
        X_trim = X
    elif shift > 0:
        y_trim = y_shift[shift:]
        X_trim = X[shift:]
    else:
        y_trim = y_shift[:shift]
        X_trim = X[:shift]

    return X_trim, y_trim

