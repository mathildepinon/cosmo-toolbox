import os
import shutil
import emcee
import h5py
import logging
import numpy as np
from typing import Dict, Optional
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor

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

    def _initialize_positions(self, nchains, nwalkers, method, seed):
        if method == "prior":
            return np.stack([
                np.atleast_2d(
                    self.init_params(n=nwalkers, seed=seed + chain_index)
                )
                for chain_index in range(nchains)
            ])
        if method == "latin_hypercube":
            from bacco.utils import latinhypercube

            unit_points = latinhypercube(
                self.ndim, nchains * nwalkers, spread=False, seed=seed
            )
            points = np.empty_like(unit_points)
            free_parameters = [
                name for name in self.priors if name not in self.fixed_parameters
            ]
            for index, name in enumerate(free_parameters):
                points[:, index] = self.priors[name].ppf(unit_points[:, index])
            if not np.all(np.isfinite(points)):
                raise ValueError(
                    "Latin-hypercube initialization produced non-finite positions; "
                    "check that each free-parameter prior has a finite PPF."
                )
            return points.reshape(nchains, nwalkers, self.ndim)
        raise ValueError(
            "init_method must be 'prior' or 'latin_hypercube'"
        )
    
    def _get_local_backend_path(self, save_fn, local_scratch_dir):
        """Map a (possibly network-mounted) save_fn to a path on local scratch disk.

        Writing the HDF5 backend directly to a network filesystem (e.g. NFS) can
        corrupt its internal B-tree metadata under frequent chunked writes
        (observed as `OSError: Can't synchronously write data (wrong B-tree
        signature)`). Instead, the backend is written to local disk and synced
        back to `save_fn` periodically and at the end of the run.
        """
        if local_scratch_dir is None:
            return save_fn
        try:
            os.makedirs(local_scratch_dir, exist_ok=True)
        except OSError as err:
            self.logger.warning(
                f"Could not create local scratch dir {local_scratch_dir} ({err}); "
                "writing HDF5 backend directly to save_fn instead."
            )
            return save_fn
        return os.path.join(local_scratch_dir, os.path.basename(save_fn))

    def _sync_backend(self, local_fn, save_fn):
        """Atomically copy the local HDF5 backend file to its final destination."""
        if local_fn is None or save_fn is None or local_fn == save_fn:
            return
        tmp_fn = str(save_fn) + ".tmp"
        shutil.copy2(local_fn, tmp_fn)
        os.replace(tmp_fn, save_fn)

    def __call__(self, nwalkers=4, niter=1000, burnin=500, check_every=100, thin_by=10,
        vectorize=False, moves=None, save_fn=None, local_scratch_dir=None, nchains=1,
        convergence_crit=0.05, initial_positions=None, seed=0, init_method="prior"):
        """Run the MCMC sampler

        Args:
            nwalkers (int, optional): number of walkers. Defaults to 4.
            niter (int, optional): number of stored iterations per chain.
            nchains (int, optional): number of independent emcee ensembles. Each
                ensemble has ``nwalkers`` walkers. Defaults to 1.
            convergence_crit (float, optional): maximum allowed value of
                ``R_hat - 1`` before the chains are considered converged.
                Ignored for the default single-chain autocorrelation check.
            initial_positions (array-like, optional): initial positions with
                shape ``(nchains, nwalkers, ndim)``. For one chain,
                ``(nwalkers, ndim)`` is also accepted.
            seed (int, optional): seed used to generate distinct initial
                positions for each chain.
            init_method (str, optional): initialization strategy used unless
                ``initial_positions`` is provided. ``"prior"`` draws from each
                free parameter's prior; ``"latin_hypercube"`` stratifies the
                combined set of walkers across all chains in prior probability.
            save_fn (str, optional): final destination of the HDF5 chain file.
                With ``nchains > 1``, one backend is written per chain using
                ``<save_fn>.chain_NNN`` names; ``Chain.load(save_fn)`` combines
                their samples.
            local_scratch_dir (str, optional): local disk directory used to stage
                the HDF5 backend while sampling, to avoid corrupting the chain
                file on network filesystems. If None (default), the HDF5 backend
                is written directly to `save_fn`.

        Returns:
            emcee.EnsembleSampler or list[emcee.EnsembleSampler]: sampler object
                for one chain, or one sampler per independent chain.
        """
        if nchains < 1:
            raise ValueError("nchains must be at least 1")
        if nwalkers < 1 or niter < 0 or thin_by < 1:
            raise ValueError(
                "nwalkers must be positive, niter non-negative, and thin_by positive"
            )
        if check_every < 1:
            raise ValueError("check_every must be at least 1")
        if not np.isfinite(convergence_crit) or convergence_crit < 0:
            raise ValueError("convergence_crit must be finite and non-negative")
        if save_fn is not None:
            save_fn = os.fspath(save_fn)

        ndim = len(self.priors.keys()) - len(self.fixed_parameters.keys())
        self.convergence_crit = convergence_crit
        if initial_positions is not None:
            initial = np.asarray(initial_positions, dtype=float)
        else:
            initial = self._initialize_positions(
                nchains, nwalkers, init_method, seed
            )
            if nchains == 1:
                initial = initial[0]
        if nchains == 1:
            if initial.shape != (nwalkers, ndim):
                raise ValueError(
                    f"initial_positions must have shape {(nwalkers, ndim)}"
                )
            if not np.all(np.isfinite(initial)):
                raise ValueError("initial_positions must contain only finite values")
            return self._run_single_chain(
                initial, nwalkers, ndim, niter, burnin, check_every, thin_by,
                vectorize, moves, save_fn, local_scratch_dir,
            )

        if initial.shape != (nchains, nwalkers, ndim):
            raise ValueError(
                "initial_positions must have shape "
                f"{(nchains, nwalkers, ndim)} when nchains > 1"
            )
        if not np.all(np.isfinite(initial)):
            raise ValueError("initial_positions must contain only finite values")

        return self._run_multiple_chains(
            initial, nwalkers, ndim, niter, burnin, check_every, thin_by,
            vectorize, moves, save_fn, local_scratch_dir, convergence_crit,
        )

    def _run_single_chain(
        self, initial, nwalkers, ndim, niter, burnin, check_every, thin_by,
        vectorize, moves, save_fn, local_scratch_dir,
    ):
        log_prob_fn = self.log_probability_batch if vectorize else self.log_probability
        resume = (save_fn is not None) and os.path.exists(save_fn)
        local_fn = None
        if save_fn is not None:
            local_fn = self._get_local_backend_path(save_fn, local_scratch_dir)
            is_new_file = not os.path.exists(save_fn)
            if resume and not os.path.exists(local_fn):
                self.logger.info(f"Copying existing chain from {save_fn} to local scratch {local_fn} before resuming.")
                shutil.copy2(save_fn, local_fn)
            backend = emcee.backends.HDFBackend(local_fn)
            if is_new_file:
                self._save_metadata(local_fn)
            if resume:
                initial = backend.get_last_sample()
                self.logger.info(f"Resuming sampling from {backend.iteration} iterations.")
        else:
            backend = None
        self.sampler = emcee.EnsembleSampler(
            nwalkers, ndim, log_prob_fn,
            vectorize=vectorize, backend=backend, moves=moves
        )
        self.samplers = [self.sampler]
        if (burnin is not None) and (burnin > 0) and (not resume):
            self.logger.info('Running burn-in.')
            state = self.sampler.run_mcmc(initial, burnin, progress=False, store=False)
            self.sampler.reset()
        else:
            state = initial
        self.old_tau = np.inf
        try:
            for sample in self.sampler.sample(state, iterations=niter, progress=False, store=True, thin_by=thin_by):
                if self.sampler.iteration % check_every:
                    continue
                converged, tau = self.check_convergence()
                accept = 100 * np.mean(self.sampler.acceptance_fraction)
                least_converged = 100 * np.max(np.abs(self.old_tau - tau) / tau)
                self.logger.info(f"Iteration {self.sampler.iteration} / Acceptance rate {accept:.2f}% / Max. autocorr. {np.max(tau):.2f} / Least converged {least_converged:.2f}%")
                self._sync_backend(local_fn, save_fn)
                if converged:
                    self.logger.info("Converged")
                    break
                self.old_tau = tau
        finally:
            self._sync_backend(local_fn, save_fn)
        return self.sampler

    def _run_multiple_chains(
        self, initial, nwalkers, ndim, niter, burnin, check_every, thin_by,
        vectorize, moves, save_fn, local_scratch_dir, convergence_crit,
    ):
        log_prob_fn = self.log_probability_batch if vectorize else self.log_probability
        samplers = []
        states = []
        backend_paths = []
        final_paths = []
        for chain_index in range(len(initial)):
            chain_save_fn = (
                f"{save_fn}.chain_{chain_index:03d}" if save_fn is not None else None
            )
            local_fn = (
                self._get_local_backend_path(chain_save_fn, local_scratch_dir)
                if chain_save_fn is not None else None
            )
            resume = chain_save_fn is not None and os.path.exists(chain_save_fn)
            if resume and local_fn != chain_save_fn and not os.path.exists(local_fn):
                shutil.copy2(chain_save_fn, local_fn)

            backend = emcee.backends.HDFBackend(local_fn) if local_fn else None
            if backend is not None and not os.path.exists(chain_save_fn):
                self._save_metadata(local_fn)
            sampler = emcee.EnsembleSampler(
                nwalkers, ndim, log_prob_fn, vectorize=vectorize,
                backend=backend, moves=moves,
            )
            if resume:
                state = backend.get_last_sample()
                self.logger.info(
                    f"Resuming chain {chain_index + 1}/{len(initial)} "
                    f"from {backend.iteration} iterations."
                )
            else:
                state = initial[chain_index]
            samplers.append(sampler)
            states.append(state)
            backend_paths.append(local_fn)
            final_paths.append(chain_save_fn)

        self.samplers = samplers
        self.sampler = samplers
        try:
            with ThreadPoolExecutor(max_workers=len(samplers)) as executor:
                burnin_futures = []
                for sampler, state in zip(samplers, states):
                    if burnin and burnin > 0 and sampler.iteration == 0:
                        burnin_futures.append(
                            executor.submit(
                                sampler.run_mcmc, state, burnin, progress=False,
                                store=False,
                            )
                        )
                    else:
                        burnin_futures.append(None)
                for index, future in enumerate(burnin_futures):
                    if future is not None:
                        states[index] = future.result()
                        samplers[index].reset()

                converged = False
                completed = 0
                while completed < niter and not converged:
                    steps = min(check_every, niter - completed)
                    futures = [
                        executor.submit(
                            sampler.run_mcmc, state, steps, progress=False,
                            store=True, thin_by=thin_by,
                        )
                        for sampler, state in zip(samplers, states)
                    ]
                    states = [future.result() for future in futures]
                    completed += steps
                    self._sync_all_backends(backend_paths, final_paths)

                    if completed % check_every != 0 and completed != niter:
                        continue
                    converged, rhat = self.check_gelman_rubin(convergence_crit)
                    self.logger.info(
                        f"Iteration {completed} / max. R_hat - 1 "
                        f"{np.max(rhat):.4f} / threshold {convergence_crit:.4f}"
                    )
                    if converged:
                        self.logger.info("Chains converged")
                        break
        finally:
            self._sync_all_backends(backend_paths, final_paths)
        return samplers

    def _sync_all_backends(self, local_paths, final_paths):
        for local_fn, save_fn in zip(local_paths, final_paths):
            self._sync_backend(local_fn, save_fn)

    def check_convergence(
        self, stop_factor=100, relative_diff=0.01, convergence_crit=None
    ):
        if len(getattr(self, "samplers", [])) > 1:
            return self.check_gelman_rubin(convergence_crit)
        tau = self.sampler.get_autocorr_time(tol=0)
        cond1 = np.all(tau * stop_factor < self.sampler.iteration)
        cond2 = np.all(np.abs(self.old_tau - tau) / tau < relative_diff)
        converged = cond1 & cond2
        return converged, tau

    def check_gelman_rubin(self, convergence_crit=None):
        """Return convergence status and per-parameter ``R_hat - 1``.

        Each independent ensemble is treated as one chain, pooling its walkers
        into that chain's sample axis.
        """
        if not hasattr(self, "samplers") or len(self.samplers) < 2:
            raise ValueError("Gelman-Rubin convergence requires at least two chains")
        if convergence_crit is None:
            convergence_crit = self.convergence_crit

        chain_samples = []
        for sampler in self.samplers:
            samples = sampler.get_chain()
            chain_samples.append(samples.reshape(-1, samples.shape[-1]))
        sample_count = min(len(chain) for chain in chain_samples)
        if sample_count < 2:
            return False, np.full(self.ndim, np.inf)
        chain_samples = np.stack([chain[-sample_count:] for chain in chain_samples])
        chain_means = np.mean(chain_samples, axis=1)
        within_variance = np.mean(np.var(chain_samples, axis=1, ddof=1), axis=0)
        between_variance = sample_count * np.var(chain_means, axis=0, ddof=1)
        variance_estimate = (
            (sample_count - 1) / sample_count * within_variance
            + between_variance / sample_count
        )
        rhat = np.ones(self.ndim, dtype=float)
        varying = within_variance > 0
        rhat[varying] = np.sqrt(variance_estimate[varying] / within_variance[varying])
        rhat[~varying & (between_variance > 0)] = np.inf
        rhat_minus_one = np.maximum(rhat - 1, 0)
        return bool(np.all(rhat_minus_one <= convergence_crit)), rhat_minus_one

    def get_chain(self, **kwargs):
        """Get the chain from the sampler

        Returns:
            np.array: chain
        """
        samplers = getattr(self, "samplers", [self.sampler])
        if len(samplers) == 1:
            sampler = samplers[0]
            samples = sampler.get_chain(**kwargs)
            logp = sampler.get_log_prob(**kwargs)
        else:
            samples = np.concatenate(
                [sampler.get_chain(**kwargs) for sampler in samplers], axis=1
            )
            logp = np.concatenate(
                [sampler.get_log_prob(**kwargs) for sampler in samplers], axis=1
            )
        return {'samples': samples, 'log_posterior': logp}
        #return {'samples': samples, 'weights': weights,
        #        'log_likelihood': logl, 'log_posterior': logp}