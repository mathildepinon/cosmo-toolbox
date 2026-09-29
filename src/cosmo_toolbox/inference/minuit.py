import time
import logging
import numpy as np
from iminuit import Minuit
from typing import Dict, Optional
from collections.abc import Iterable


class MinuitProfiler:
    def __init__(
        self,
        observation,
        precision_matrix,
        theory_model,
        ranges: Optional[Dict[str, tuple]] = {},
        labels: Dict[str, str] = {},
        fixed_params: Dict[str, float] = {},
        start: Dict[str, float] = None,
        params_covariance: np.ndarray[float] = None,
        run_simplex: bool = True,
        run_hesse: bool = True,
        tol: float = 0.1,
        strategy: int = 1
    ):
        self.theory_model = theory_model if isinstance(theory_model, Iterable) else [theory_model]
        self.fixed_params = fixed_params
        self.varied_params = [param for param in labels.keys() if param not in fixed_params.keys()]
        self.observation = observation
        self.ranges = ranges
        self.labels = labels
        self.precision_matrix = precision_matrix
        self.ndof = len(self.observation) - len(self.varied_params)
        self.params_covariance = params_covariance
        self.start = start
        self.run_simplex = run_simplex
        self.run_hesse = run_hesse
        self.tol = tol
        self.strategy = strategy
        self.logger = logging.getLogger('MinuitProfiler')
        self.logger.info('Initializing MinuitProfiler.')
        self.logger.info(f'Free parameters: {self.varied_params}')
        self.logger.info(f'Fixed parameters: {[key for key in labels.keys() if key in fixed_params.keys()]}')

        self.minuit_params = {}
        self.minuit_params['name'] = self.varied_params

    def get_start(self, limits=None, seed=0):
        if self.start is not None:
            start = {key: self.start[key]for key in self.varied_params}
            return start
        if limits is None:
            limits = self.ranges
        rng = np.random.default_rng(seed)
        start = {key: rng.uniform(limits[key][0], limits[key][1])
                 for key in self.varied_params}
        return start

    def _minimize_one(self, start, ncall=None, iterate=5):
        t0 = time.time()
        profile = {}
        minuit = Minuit(self.log_likelihood_minuit, **start, **self.minuit_params)
        print(minuit.errors)
        minuit.tol = self.tol
        minuit.strategy = self.strategy
        for param in start.keys():
            minuit.limits[param] = (self.ranges[param][0], self.ranges[param][1])
        minuit.errordef = Minuit.LIKELIHOOD
        if self.params_covariance is not None:
            for i in range(len(self.varied_params)):
                minuit.errors[i] = np.sqrt(self.params_covariance[i, i])
        if self.run_simplex:
            minuit.simplex()
        minuit.migrad(ncall=ncall, iterate=iterate)
        if self.run_hesse:
            minuit.hesse()
        #bestfit = {param: minuit.values[param] for param in self.varied_params}
        #errors = {param: minuit.errors[param] for param in self.varied_params}
        #chi2 = self.log_likelihood(list(bestfit.values()))
        #profile['bestfit'] = bestfit
        #profile['errors'] = errors
        #profile['chi2'] = chi2
        self.logger.info(f'Minimization took {time.time() - t0:.2f} s.')
        self.logger.info(f"$\\chi^2$/$n_\\mathrm{{dof}}$ = {minuit.fval:.1f} / {self.ndof:.0f} = {minuit.fval/self.ndof:.1f}")
        self.parameters = minuit.parameters
        self.fval = minuit.fval
        self.valid = minuit.valid
        self.params = minuit.params
        self.params_covariance = minuit.covariance
        return minuit
        
    def minimize(self, niter=1, nstart=1, sigma_iter=3):
        profiles_glob = []
        for i in range(niter):
            profiles = []
            for j in range(nstart):
                limits = self.ranges if i == 0 else limits
                profiles.append(self._minimize_one(self.get_start(limits=limits)))
            profiles = sorted(profiles, key=lambda x: x['chi2'])[0]
            limits = {key: (profiles['bestfit'][key] - sigma_iter * profiles['errors'][key],
                            profiles['bestfit'][key] + sigma_iter * profiles['errors'][key])
                      for key in self.varied_params}
            profiles_glob.append(profiles)
            self.logger.info(f'Iteration {i+1}/{niter}: best chi2 = {profiles["chi2"]}')
        return profiles_glob

    def fill_params(self, theta):
        """Fill the parameter vector to include fixed parameters

        Args:
            theta (np.array): input parameters

        Returns:
            np.array: filled parameters
        """
        params = np.ones(len(self.labels.keys()))
        itheta = 0
        for i, param in enumerate(self.labels.keys()):
            if param not in self.fixed_params.keys():
                params[i] = theta[itheta]
                itheta += 1
            else:
                params[i] = self.fixed_params[param]
        return params

    def get_model_prediction(self, theta):
        """Get model prediction

        Args:
            theta (np.array): input parameters

        Returns:
            np.array: model prediction
        """
        prediction = []
        for model in self.theory_model:
            pred = model(theta)
            prediction.append(pred)
        prediction = np.concatenate(prediction, axis=-1)
        return prediction

    def log_likelihood(self, theta):
        """Log likelihood function

        Args:
            theta (np.array): input parameters

        Returns:
            float: log likelihood
        """
        theta = np.array(theta)
        params = self.fill_params_batch(theta) if len(theta.shape) > 1 else self.fill_params(theta)
        prediction = self.get_model_prediction(params)
        diff = self.observation - prediction
        if len(theta.shape) > 1:
            return [0.5 * diff[i] @ self.precision_matrix @ diff[i].T for i in range(len(theta))]
        return 0.5 * diff @ self.precision_matrix @ diff.T

    def log_likelihood_minuit(self, *theta):
        return self.log_likelihood(theta)
    
    def save(self, filename):
        result = {
            "values": {param: self.params[param].value for param in self.parameters},
            "errors": {param: self.params[param].error for param in self.parameters},
            "fixed_params": self.fixed_params,
            "fval": self.fval,
            "covariance": np.array(self.params_covariance),
            "valid": self.valid,
            "labels": self.labels,
        }
        result['params'] = result['values']
        result['params'].update(self.fixed_params)
        np.save(filename, result)