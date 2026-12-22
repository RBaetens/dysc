import numpy as np
from sklearn.model_selection import cross_validate

from .utils import _check_Xy
from .HorizonEstimator import HorizonEstimator


def cross_val_predict_horizon(estimator: HorizonEstimator, 
                              X: np.ndarray, 
                              y: np.ndarray, 
                              **kwargs) -> dict:
    """Substitution for cross_val_predict() from scikit-learn that 
    works for HorizonEstimator. 

    ### Parameters
    - estimator: HorizonEstimator

        The estimator to cross_validate.

    - X: array

        2D np.ndarray where the columns are the features and the rows 
        are the samples. Should be ordered chronologically and have 
        a constant sampling time. 

    - y: array

        2D np.ndarray where the columns are the targets and the rows 
        are the samples. Should be ordered chronologically and have 
        a constant sampling time. 

    - **kwargs: any

        Any keyword arguments. The same are allowed as in scikit-learn's 
        cross_val_predict(). Think of groups and cv. 
    
    ### Returns
    - y: dict
    
        Dictionary of 2D arrays with the elements of horizon as the keys.
        y[horizon[0]] returns the predictions for the first element in horizon, 
        for example.
    """

    # Checks
    if not isinstance(estimator, HorizonEstimator):
        raise TypeError(f"estimator should be of type HorizonEstimator, but is of type {type(estimator)} instead.")
    _check_Xy(X, y)

    # Cross-validate and unpack
    cv_res = cross_validate(estimator, X, y, return_estimator=True, return_indices=True, **kwargs)
    cv_idxs = cv_res["indices"]
    cv_idxs_test = cv_idxs["test"]
    cv_estimators = cv_res["estimator"]

    # Initialize result
    cv_pred = {}
    for e in estimator.horizon_:
        cv_pred[e] = []

    # Make predictions
    for i in np.arange(len(cv_estimators)):
        cv_pred_i = cv_estimators[i].predict(X[cv_idxs_test[i]])
        for e in estimator.horizon_:
            cv_pred[e].append(cv_pred_i[e])

    # Concatenate
    for e in estimator.horizon_:
        cv_pred[e] = np.concatenate(cv_pred[e], axis=0)

    return cv_pred