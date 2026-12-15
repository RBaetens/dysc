import numpy as np
import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.utils import shuffle

from ..utils import checks
from ..processes import StateDependentGaussianWhiteNoise, StationaryGaussianWhiteNoise


class KnnErrors(BaseEstimator):
    """Provides an object to store errors made by regressors, 
    and associated methods to efficiently retrieve local means 
    and covariances of the errors. Relies on a KNN approach in 
    the space of the regression targets, using sklearn.NearestNeighbors 
    under the hood.

    ### Parameters:
    - k: int (Optional)

        The amount of neighbors to use in mean and covariance 
        calculations. Should be sufficiently high for accurate 
        results, should be higher for higher dimension of the 
        regression targets. Default is 100.

    - reduce: bool (Optional)

        If False, the NearestNeighbors object containing the 
        errors is used to calculate the mean and covariance 
        every time get_mu or get_cov is called. 
        If True, a second, smaller NearestNeighbors object is 
        created that contains pre-computed means and covariances.
        Setting this to True significantly increases fitting time, 
        but also signififcantly reduces evaluation time of get_mu 
        and get_cov. Default is True.
    
    - reduction: number (Optional)

        Only used if reduce is True. Factor of size reduction
        of the NearestNeighbors object.
    
    - random_state: None or int (Optional)

        For reproducibility. Default is None.
    """

    def __init__(self, 
                 k: int = 100, 
                 reduce: bool = True, 
                 reduction: float | int = 10, 
                 random_state: int | None = None):
        
        checks.is_strict_pos_int(k, "k")
        self.k = k

        checks.is_bool(reduce, "reduce")
        self.reduce = reduce

        checks.is_strict_pos_num(reduction, "reduction")
        self.reduction = reduction

        if not (random_state is None):
            checks.is_int(random_state, "random_state")
        self.random_state = random_state
        self.rng = np.random.default_rng(seed=random_state)

        self.is_fitted_ = False

        return

    def fit(self, x: np.ndarray, pred: np.ndarray):

        """Fit the KnnErrors estimator.

        ### Parameters
        - x: array

            2D-array with ground truth samples in the space 
            of regression targets.

        - pred: array

            2D-array of same shape as x, with predictions by some 
            regressor. The fitted KnnErrors object then characterizes
            the errors by this regressor as a function of the ground 
            truth.
        """

        # Input checking
        checks.is_mat(x, "x")
        checks.is_mat(pred, "pred")
        if x.shape != pred.shape:
            raise ValueError(f"x and pred should have the same shape, but are of shape {x.shape} and {pred.shape}, respectively.")

        # Initializing
        self.npts, self.n = x.shape
        errors = pred - x
        self.errors = errors
        self.states = x
        self.nn_states = NearestNeighbors(n_neighbors=self.k)
        self.nn_states.fit(x)
        self.is_fitted_ = True

        # Reduction
        if self.reduce:
            # Number of points in reduced NearestNeighbours object
            self.npts_reduced = int(np.floor(self.npts/self.reduction))

            # Calculate average distance of the k nearest neighbours of each point
            distances_neighbors, idxs_neighbors = self.nn_states.kneighbors(self.states)
            avg_distance_per_state = np.mean(distances_neighbors, axis=1)

            ### Sample npts_reduced points, likelihood of sampling a point is larger for larger average distance
            # Initialize mask, store distances and original indices in one array, initialize part of output
            mask = np.ones(self.npts, np.bool)
            dist_idx_arr = np.concat((avg_distance_per_state.reshape((-1, 1)), np.arange(self.npts).reshape((-1, 1))), axis=1)
            drawn_state_idxs = np.zeros(self.npts_reduced, dtype=int)

            random_dists = self.rng.random(self.npts_reduced)

            self.means_reduced = np.zeros((self.npts_reduced, self.n))
            self.covs_reduced = np.zeros((self.npts_reduced, self.n, self.n))

            for i in np.arange(self.npts_reduced):
                # Apply mask to make redrawing the same point impossible, normalize to maximum distance
                masked_dist_idx_arr = dist_idx_arr[mask]
                max_distance = np.max(masked_dist_idx_arr[:, 0])
                masked_dist_idx_arr[:, 0] = masked_dist_idx_arr[:, 0]/max_distance

                # Draw random number and sample point with closest normalized difference
                j = np.argmax(masked_dist_idx_arr[:, 0] > random_dists[i])

                # Store sampled index and update mask
                drawn_state_idx = int(masked_dist_idx_arr[j, 1])
                mask[drawn_state_idx] = 0
                drawn_state_idxs[i] = drawn_state_idx

                # Calculate local mean and covariance of the errors for the sampled point and store
                local_errors = self.errors[idxs_neighbors[drawn_state_idx]]
                self.means_reduced[i] = np.mean(local_errors, axis=0)
                self.covs_reduced[i] = np.cov(local_errors, rowvar=False)

            # Create reduced NearestNeighbors object and associated attributes now that we know which states to use
            self.states_reduced = self.states[drawn_state_idxs]
            self.nn_states_reduced = NearestNeighbors(n_neighbors=1)
            self.nn_states_reduced.fit(self.states_reduced)
            
        else:
            self.means_reduced = None
            self.covs_reduced = None
            self.states_reduced = None
            self.nn_states_reduced = None

        return

    def predict(self, x: np.ndarray, exact: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Returns the estimated local bias and covariance of the error 
        near x, where x are samples in the space of the regression targets.

        ### Parameters
        - x: array

            2-D array of the samples to estimate the local bias and 
            covariance of the error for.

        - exact: bool

            Whether to return the most exact possible estimate, even 
            if the model was reduced. Setting this to True significantly 
            slows down the predictions. Default is False.
        
        ### Returns
        - bias_local: array

            Estimate(s) of the local bias of the error. Same shape as x.

        - cov_local: array

            Estimate(s) of the local covariance of the error. Of shape 
            (n_samples, n, n), with n the dimension of the space of the 
            regression targets. 
        """

        # Checks
        if not self.is_fitted_:
            raise RuntimeError("KnnErrors is not fitted yet. Call fit before calling predict.")

        checks.is_mat(x, "x")
        if x.shape[1] != self.n:
            raise ValueError(f"x should have {self.n} features/columns but is of shape {x.shape} instead.")

        checks.is_bool(exact, "exact")

        # Initialize outputs
        npts = x.shape[0]
        bias_local = np.zeros((npts, self.n))
        cov_local = np.zeros((npts, self.n, self.n))
        
        if self.reduce and not(exact):
            nearest_idxs = self.nn_states_reduced.kneighbors(x, return_distance=False)
            for i in np.arange(npts):
                bias_local[i] = self.means_reduced[nearest_idxs[i, 0]]
                cov_local[i] = self.covs_reduced[nearest_idxs[i, 0]]
        else:
            nearest_idxs = self.nn_states.kneighbors(x, return_distance=False)
            for i in np.arange(npts):
                nearest_errors = self.errors[nearest_idxs[i]]
                bias_local[i] = np.mean(nearest_errors, axis=0)
                cov_local[i] = np.cov(nearest_errors, rowvar=False)

        return bias_local, cov_local

    def visualize(self, max_plot_dim: int = 3):
        """Make a plot of the dependence of the errors on the 
        position of the sample in the space of the regression 
        targets. Makes 1-, 2- or 3-D plots for low dimensional 
        spaces. Uses PCA to plot high dimensional spaces. 

        ### Parameters
        - max_plot_dim: int (Optional)
            Places an upper limit on the dimensions of the plot. 
            Default is 3.
        """

        # Check input
        checks.is_strict_pos_int(max_plot_dim, "max_plot_dim")
        if max_plot_dim > 3:
            max_plot_dim = 3
        plot_dim = min(self.n, max_plot_dim)

        # Select states to plot
        if self.npts > 5000:
            states_plot = shuffle(self.states, random_state=self.random_state)
        else:
            states_plot = self.states
        npts_plot = states_plot.shape[0]

        # Find associated covariances
        avg_vars_plot = np.zeros(npts_plot)
        _, covs_plot = self.predict(states_plot)
        for i in np.arange(npts_plot):
            avg_vars_plot[i] = np.mean(np.diag(covs_plot[i]))

        # Perform dimensionality reduction for plotting
        if (plot_dim == 1) and (self.n > 1):
            pca = PCA(n_components=1)
            states_plot_pca = pca.fit_transform(states_plot)
        elif (plot_dim == 2) and (self.n > 2):
            pca = PCA(n_components=2)
            states_plot_pca = pca.fit_transform(states_plot)
        elif (plot_dim == 3) and (self.n > 3):
            pca = PCA(n_components=3)
            states_plot_pca = pca.fit_transform(states_plot)
        else:
            states_plot_pca = states_plot

        # Plot
        if plot_dim == 3:
            fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
            ax.set_proj_type("ortho")
        else:
            fig, ax = plt.subplots()

        if self.reduce:
            ax.set_title("Average (over dimensions) variance (using reduced estimate) for data samples")
        else:
            ax.set_title("Average (over dimensions) variance for data samples")

        if plot_dim == 1:
            scatter_plot = ax.scatter(states_plot_pca[:, 0], avg_vars_plot, 
                                      c=avg_vars_plot, cmap="inferno")
        elif plot_dim == 2:
            scatter_plot = ax.scatter(states_plot_pca[:, 0], states_plot_pca[:, 1], 
                                      c=avg_vars_plot, cmap="inferno")
        else:
            scatter_plot = ax.scatter(states_plot_pca[:, 0], states_plot_pca[:, 1], states_plot[:, 2], 
                                      c=avg_vars_plot, cmap="inferno")

        if plot_dim == 1:
            if self.n > 1:
                ax.set_xlabel("axis 0 after PCA")
                ax.set_ylabel("Variance")
            else:
                ax.set_xlabel("x")
                ax.set_ylabel("Variance")
        elif plot_dim == 2:
            if self.n > 2:
                ax.set_xlabel("axis 0 after PCA")
                ax.set_ylabel("axis 1 after PCA")
            else:
                ax.set_xlabel("x[0]")
                ax.set_ylabel("x[1]")
            fig.colorbar(scatter_plot, ax=ax, shrink=0.8, location="right", pad=0.2)
        else:
            if self.n > 3:
                ax.set_xlabel("axis 0 after PCA")
                ax.set_ylabel("axis 1 after PCA")
                ax.set_zlabel("axis 2 after PCA")
            else:
                ax.set_xlabel("x[0]")
                ax.set_ylabel("x[1]")
                ax.set_zlabel("x[2]")
            fig.colorbar(scatter_plot, ax=ax, shrink=0.8, location="right", pad=0.2)

        plt.show()

        return

    def as_noise(self, 
                 state_dependent: bool = True, 
                 bias: str = "extra_cov", 
                 noise_seed: int | None = None
                 ) -> StationaryGaussianWhiteNoise | StateDependentGaussianWhiteNoise:
        
        """Return a noise process that mimics the errors made by 
        the regressor.

        ### Parameters
        - state_dependent: bool (Optional)

            Whether to return a state-dependent or stationary 
            noise process. Default is True.

        - bias: "ignore" | "exact" | "extra_cov" (Optional)

            How to handle the bias when the errors are represented 
            as noise. "ignore" sets the expected value of the noise 
            to zero and makes no further changes. "exact" sets the 
            expected value of the noise (as a function of the state). 
            "extra_cov" integrates the bias into the covariance matrix 
            by squaring it and adding it to the diagonal. Default 
            is "extra_cov".

        - noise_seed: int or None (Optional)

            Seed for the resulting noise process. Default is None.

        ### Returns
        - noise_process: StateDependentGaussianWhiteNoise

            Noise process that allows state-dependent sampling.
        """

        # Input checks
        checks.is_bool(state_dependent, "state_dependent")
        if not bias in ["ignore", "exact", "extra_cov"]:
            raise ValueError(f"bias should be 'ignore', 'exact' or 'extra_cov' but is {bias} instead.")
        if not (noise_seed is None):
            checks.is_int(noise_seed, "noise_seed")

        if state_dependent:
            # Define mu function/array and cov function
            if bias == "ignore":
                mu = np.zeros(self.n)
                def cov(x):
                    _, cov_local = self.predict(x.reshape((1, -1)))
                    return cov_local[0]
            elif bias == "exact":
                def mu(x):
                    mu_local, _ = self.predict(x.reshape((1, -1)))
                    return mu_local[0]
                def cov(x):
                    _, cov_local = self.predict(x.reshape((1, -1)))
                    return cov_local[0]
            else:
                mu = np.zeros(self.n)
                def cov(x):
                    bias_local, cov_local = self.predict(x.reshape((1, -1)))
                    return (cov_local[0] + np.diag(bias_local[0]**2))

            # Instantiate process
            noise_process = StateDependentGaussianWhiteNoise(self.n, mu, cov, seed=noise_seed)

        else:
            # Calculate global mean and covariance of the errors
            if bias == "ignore":
                mu = np.zeros(self.n)
                cov = np.cov(self.errors, rowvar=False)
            elif bias == "exact":
                mu = np.mean(self.errors, axis=0)
                cov = np.cov(self.errors, rowvar=False)
            else:
                mu = np.zeros(self.n)
                cov = np.cov(self.errors, rowvar=False) + np.diag(np.mean(self.errors, axis=0)**2)

            # Instantiate process
            noise_process = StationaryGaussianWhiteNoise(n=self.n, mu=mu, cov=cov, seed=noise_seed)


        return noise_process
