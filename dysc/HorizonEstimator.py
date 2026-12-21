from copy import deepcopy

import numpy as np
import numpy .typing as npt
from sklearn.base import BaseEstimator, MetaEstimatorMixin, is_classifier, clone
from sklearn.utils import get_tags
from sklearn.metrics import r2_score

from .utils import checks


#####################
# HORIZON ESTIMATOR #
#####################

class HorizonEstimator(MetaEstimatorMixin, BaseEstimator):
    """HorizonEstimator extends any BaseEstimator so that it can make 
    predictions for the past, present and future based on one training 
    dataset of timeseries data.
    
    ### Parameters
    - estimator: BaseEstimator

        The estimator to be extended. Should have a fit() and predict() 
        method.

    - horizon: arraylike of int, or int

        The times, expressed in samples, for which an estimator should 
        be trained. Negative values correspond to the past, 0 to the 
        present, and positive values to the future. So, for example, 
        5 corresponds to training an estimator to predict the target 
        5 samples into the future, based on only the features at time 0. 
        If arraylike, elements should be monotonically increasing. 

    - estimator_params: list or tuple of dict, or dict

        The parameters to pass on to estimator before training. Can 
        be one set of parameters, or one per element in horizon. 

    ### Attributes
    - n_estimators_: int

        The number of instances of estimator used. Corresponds to 
        the length of horizon.
    """

    def __init__(self, 
                 estimator: BaseEstimator, 
                 horizon: npt.ArrayLike | int, 
                 estimator_params: list[dict] | tuple[dict] | dict | None = None):

        # estimator
        checks.is_fit_predict_estimator(estimator, "estimator")
        self.estimator = estimator

        # horizon            
        if isinstance(horizon, list):
            e_prev = -np.inf
            for e in horizon:
                checks.is_int(e, "The elements of horizon")
                if e <= e_prev:
                    raise ValueError("horizon should be monotonically increasing.")
                e_prev = e
        elif not isinstance(horizon, int):
            raise TypeError(f"horizon should be of type int or list but is of type {type(horizon)} instead.")
        self.horizon = horizon

        # estimator_params
        if isinstance(estimator_params, (list, tuple)):
            for e in estimator_params:
                if not isinstance(e, dict):
                    raise TypeError(f"The elements of estimator_params should be of type dict, but found {type(e)} instead.")
        elif not (isinstance(estimator_params, dict) or (estimator_params is None)):
            raise TypeError(f"estimator_params should be dict, None or a list/tuple of dicts, but is of type {type(estimator_params)} instead.")
        self.estimator_params = estimator_params

        return

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        inner = get_tags(self.estimator)
        tags.estimator_type = inner.estimator_type
        tags.classifier_tags = deepcopy(inner.classifier_tags)
        tags.regressor_tags = deepcopy(inner.regressor_tags)
        tags.target_tags.required = True
        return tags

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Fit the HorizonEstimator.
        
        ### Parameters
        - X: array

            2D np.ndarray where the columns are the features and the rows 
            are the samples. Should be ordered chronologically and have 
            a constant sampling time. 

        - y: array

            2D np.ndarray where the columns are the targets and the rows 
            are the samples. Should be ordered chronologically and have 
            a constant sampling time. 
        """

        # Input checking
        _check_Xy(X, y)

        ### Initializing
        # Get n_estimators_ and horizon_
        if isinstance(self.horizon, int):
            self.n_estimators_ = 1
            self.horizon_ = [self.horizon]
        else:
            self.n_estimators_ = len(self.horizon)
            self.horizon_ = self.horizon

        # Get estimators_
        if isinstance(self.estimator_params, dict):
            try:
                self.estimators_ = [clone(self.estimator).set_params(self.estimator_params) for _ in np.arange(self.n_estimators_)]
            except:
                raise ValueError(f"Cannot assign parameters {self.estimator_params} to estimator {self.estimator}.")
        elif isinstance(self.estimator_params, (list, tuple)):
            if len(self.estimator_params) != self.n_estimators_:
                raise ValueError(f"Size of estimator_params ({len(self.estimator_params)}) does not match size of horizon ({self.n_estimators_}).")
            self.estimators_ = []
            for params in self.estimator_params:
                try:
                    self.estimators_.append(clone(self.estimator).set_params(params))
                except:
                    raise ValueError(f"Cannot assign parameters {params} to estimator {self.estimator}.")
        else:
            self.estimators_ = [clone(self.estimator) for _ in np.arange(self.n_estimators_)]

        # Get the right data for every estimator and fit
        for i in np.arange(self.n_estimators_):
            X_trim_i, y_trim_i = apply_shift(X, y, self.horizon_[i])
            self.estimators_[i].fit(X_trim_i, y_trim_i)

        self.is_fitted_ = True

        return self

    def predict(self, X: np.ndarray) -> dict:
        """Make predictions with the HorizonEstimator.

        ### Parameters
        - X: array
        
            2D np.ndarray where the columns are the features and the rows 
            are the samples. 
        
        ### Returns
        - y: dict

            Dictionary of 2D arrays with the elements of horizon as the keys.
            y[horizon[0]] returns the predictions for the first element in horizon, 
            for example.
        """

        # Checks
        checks.is_mat(X, "X")
        if not self.is_fitted_:
            raise RuntimeError(f"HorizonEstimator is not fitted yet. Call fit() before calling predict().")

        # Actually predict
        y = {}
        for i in np.arange(self.n_estimators_):
            y[self.horizon_[i]] = self.estimators_[i].predict(X)

        return y

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Score the HorizonEstimator. Uses R2-score if estimator 
        is a regressor and accuracy if estimator is a classifier.

        ### Parameters
        - X: array

            2D np.ndarray where the columns are the features and the rows 
            are the samples. Should be ordered chronologically and have 
            a constant sampling time. 

        - y: array

            2D np.ndarray where the columns are the targets and the rows 
            are the samples. Should be ordered chronologically and have 
            a constant sampling time. 
        
        ### Returns
        - score: float

            The R2-score or accuracy as a float.
        """

        # Input checking
        _check_Xy(X, y)

        # Get the right data for every element in horizon and score corresponding estimator
        scores = np.zeros(self.n_estimators_)
        for i in np.arange(self.n_estimators_):
            X_trim_i, y_trim_i = apply_shift(X, y, self.horizon_[i])
            y_trim_i_pred = self.estimators_[i].predict(X_trim_i)
            if is_classifier(self):
                scores[i] = np.mean(y_trim_i == y_trim_i_pred)
            else:
                scores[i] = r2_score(y_trim_i, y_trim_i_pred)
        score = np.mean(scores)
        
        return score


############################
# INPUT CHECKING FUNCTIONS #
############################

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
    checks.is_mat(X, "X")
    checks.is_mat(y, "y")
    checks.is_int(shift, "shift")

    n_pts, _ = X.shape
    n_pts_y, _ = y.shape
    if n_pts != n_pts_y:
        raise ValueError(f"X and y must have equal amount of rows, but are of shapes {X.shape} and {y.shape}, respectively.")

    if np.abs(shift) >= n_pts:
        raise ValueError(f"The absolute value of shift ({np.abs(shift)}) should be smaller than the number of samples ({n_pts}).")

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


#############################
# MODEL SELECTION FUNCTIONS #
#############################

def cross_val_predict_horizon(estimator: HorizonEstimator, 
                              X: np.ndarray, 
                              y: np.ndarray) -> dict:
    return

