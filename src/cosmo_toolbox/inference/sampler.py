import os
import emcee
import h5py
import logging
import numpy as np
from typing import Dict, Optional
from collections.abc import Iterable

from .base import BaseSampler


class EmceeSampler(BaseSampler):
    def __init__(
        self,
        observation,
        precision_matrix,
        theory_model,
        priors,
        ranges: Optional[Dict[str, tuple]] = {},
        labels: Dict[str, str] = {},
        fixed_parameters: Dict[str, float] = {},
        only_prior: str = False
    ):
        super().__init__(observation, precision_matrix, theory_model, priors, ranges, labels, fixed_parameters, only_prior=only_prior)
        self.logger.info('Initializing EmceeSampler.')
        self.theory_model = theory_model if isinstance(theory_model, Iterable) else [theory_model]

    def fill_params(self, theta):
        """Fill the parameter vector to include fixed parameters

        Args:
            theta (np.array): input parameters

        Returns:
            np.array: filled parameters
        """
        all_params = np.array(list(self.priors.keys()))
        filled_params = np.ones(len(all_params))
        is_fixed = np.isin(all_params, list(self.fixed_parameters.keys()))
        filled_params[is_fixed] = np.array([self.fixed_parameters[param] for param in all_params[is_fixed]])
        filled_params[~is_fixed] = theta
        return filled_params

    def fill_params_batch(self, thetas):
        """Fill the batch of parameter vectors to include fixed parameters

        Args:
            thetas (np.array): input parameters

        Returns:
            np.array: filled parameters
        """
        if len(thetas.shape) == 1:
            filled_params = self.fill_params(thetas)
        else:
            all_params = np.array(list(self.priors.keys()))
            filled_params = np.ones((len(thetas), len(all_params)))
            is_fixed = np.isin(all_params, list(self.fixed_parameters.keys()))
            filled_params[..., is_fixed] = np.array([self.fixed_parameters[param] for param in all_params[is_fixed]])
            filled_params[...,~is_fixed] = thetas
        return filled_params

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
        params = self.fill_params_batch(theta) if len(theta.shape) > 1 else self.fill_params(theta)
        prediction = self.get_model_prediction(params)
        if self.only_prior:
            return np.all(np.isnan(prediction), axis=-1)
        mask_infinite = ~np.all(np.isfinite(prediction), axis=-1)
        # if np.any(mask_infinite):
        #     self.logger.warning('Encountered infinite values in the prediction, setting the log-likelihood to -inf.')
        diff = self.observation - prediction
        if len(theta.shape) > 1:
            res = -0.5 * np.sum(diff * np.dot(self.precision_matrix, diff.T).T, axis=-1)
            if np.any(mask_infinite):
                res[mask_infinite] = -np.inf
            return res
        else:
            res = -0.5 * diff @ self.precision_matrix @ diff.T
            if ~np.isfinite(res):
                res = -np.inf
            return res

    def log_prior(self, theta):
        """Log prior function

        Args:
            theta (np.array): input parameters

        Returns:
            float: log prior
        """
        lp = np.zeros(theta.shape)
        all_params = np.array(list(self.priors.keys()))
        is_fixed = np.isin(all_params, list(self.fixed_parameters.keys()))
        log_priors = [self.priors[param].logpdf(theta[..., i]) for i, param in enumerate(all_params[~is_fixed])]
        lp = np.array(log_priors).T
        is_infinite = np.any(~np.isfinite(lp), axis=-1)
        lp[is_infinite] = -np.inf
        return np.sum(lp, axis=-1)

    def log_probability(self, theta):
        """Log (posterior) probability function

        Args:
            theta (np.array): input parameters

        Returns:
            float: log posterior probability
        """
        lp = self.log_prior(theta)
        ll = self.log_likelihood(theta)
        if not np.isfinite(lp):
            return -np.inf
        if self.only_prior:
            return lp
        return lp + ll

    def log_probability_batch(self, thetas):
        """Batch log probability function

        Args:
            thetas (np.array): input parameters

        Returns:
            np.array: log posterior probability
        """
        log_prior = self.log_prior(thetas)
        log_like = self.log_likelihood(thetas)
        if self.only_prior:
            mask = log_like
            log_prior[mask] = -np.inf
            return log_prior
        return log_prior + log_like

    def init_params(self, n=1, seed=0):
        """Initialize parameters

        Returns:
            np.array: initial parameters
        """
        rng = np.random.default_rng(seed)
        if n > 1:
            params = np.ones((n, self.ndim))
        else:
            params = np.ones(self.ndim)
        itheta = 0
        for i, param in enumerate(self.priors.keys()):
            if param not in self.fixed_parameters.keys():
                dist = self.priors[param]
                params[..., itheta] = dist.rvs(size=n, random_state=rng)
                itheta += 1
            else:
                continue
        return params
    
    def __call__(self, nwalkers=4, niter=1000, burnin=500, check_every=100, thin_by=10,
        vectorize=False, moves=None, save_fn=None):
        """Run the MCMC sampler

        Args:
            nwalkers (int, optional): number of walkers. Defaults to 4.
            nsteps (int, optional): number of steps. Defaults to 1000.

        Returns:
            emcee.EnsembleSampler: emcee sampler object
        """
        ndim = len(self.priors.keys()) - len(self.fixed_parameters.keys())
        initial = self.init_params(n=nwalkers) #+ 1e-4 * np.random.randn(nwalkers, ndim)
        log_prob_fn = self.log_probability_batch if vectorize else self.log_probability
        resume = (save_fn is not None) and os.path.exists(save_fn)
        if save_fn is not None:
            is_new_file = not os.path.exists(save_fn)
            backend = emcee.backends.HDFBackend(save_fn)
            if is_new_file:
                self._save_metadata(save_fn)
            if resume:
                initial = backend.get_last_sample()
                self.logger.info(f"Resuming sampling from {backend.iteration} iterations.")
        else:
            backend = None
        self.sampler = emcee.EnsembleSampler(
            nwalkers, ndim, log_prob_fn,
            vectorize=vectorize, backend=backend
        )
        if (burnin is not None) and (burnin > 0) and (not resume):
            self.logger.info('Running burn-in.')
            state = self.sampler.run_mcmc(initial, burnin, progress=False, store=False)
            self.sampler.reset()
        else:
            state = initial
        self.old_tau = np.inf
        for sample in self.sampler.sample(state, iterations=niter, progress=False, store=True, thin_by=thin_by):
            if self.sampler.iteration % check_every:
                continue
            converged, tau = self.check_convergence()
            accept = 100 * np.mean(self.sampler.acceptance_fraction)
            least_converged = 100 * np.max(np.abs(self.old_tau - tau) / tau)
            self.logger.info(f"Iteration {self.sampler.iteration} / Acceptance rate {accept:.2f}% / Max. autocorr. {np.max(tau):.2f} / Least converged {least_converged:.2f}%")
            if converged:
                self.logger.info("Converged")
                break            
            self.old_tau = tau
        return self.sampler

    def check_convergence(self, stop_factor=100, relative_diff=0.01):
        tau = self.sampler.get_autocorr_time(tol=0)
        cond1 = np.all(tau * stop_factor < self.sampler.iteration)
        cond2 = np.all(np.abs(self.old_tau - tau) / tau < relative_diff)
        converged = cond1 & cond2
        return converged, tau

    def get_chain(self, **kwargs):
        """Get the chain from the sampler

        Returns:
            np.array: chain
        """
        samples = self.sampler.get_chain(**kwargs)
        #weights = logl = logp = None
        #samples, weights, logl, logp = self.sampler.posterior()
        logp = self.sampler.get_log_prob(**kwargs)
        return {'samples': samples, 'log_posterior': logp}
        #return {'samples': samples, 'weights': weights,
        #        'log_likelihood': logl, 'log_posterior': logp}