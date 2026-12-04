import os
import shutil
import time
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

    def _write_burnin_metadata(self, local_fn, n_burnin):
        """Record the number of burn-in steps as HDF5 metadata, so ``Chain.load``
        can auto-discard them without the user needing to inspect the trace first.
        """
        if local_fn is None:
            return
        with h5py.File(local_fn, "a") as f:
            meta = f.require_group("metadata")
            meta.attrs["n_burnin"] = n_burnin

    def _read_burnin_metadata(self, local_fn):
        """Read back the number of burn-in steps recorded by a previous run.

        Returns 0 if the file, group, or attribute does not exist (e.g. chains
        written before this feature was added).
        """
        if local_fn is None or not os.path.exists(local_fn):
            return 0
        try:
            with h5py.File(local_fn, "r") as f:
                return int(f["metadata"].attrs.get("n_burnin", 0))
        except (KeyError, OSError):
            return 0

    def _convergence_discard(self, n_total, n_burnin):
        """Number of steps to discard from the front of the chain before computing
        convergence diagnostics: the fixed ``n_burnin`` warm-up (already excluded
        from the stored chain's "real" sampling region conceptually, though it
        remains on disk) plus an additional ``self.convergence_burnin`` fraction
        (or step count) of whatever has accumulated since then. Re-derived from
        the *current* chain length every time this is called, so it stays valid
        as the chain grows.
        """
        remaining = max(n_total - n_burnin, 0)
        convergence_burnin = getattr(self, "convergence_burnin", 0.0) or 0.0
        if 0 < convergence_burnin < 1:
            extra = int(convergence_burnin * remaining)
        else:
            extra = int(convergence_burnin)
        discard = n_burnin + extra
        return min(discard, max(n_total - 1, 0))

    def _log_timing_summary(self, total_time):
        """Log a summary of how much time was spent on convergence checks and
        backend syncs relative to the total run time, to assess overhead.
        """
        time_in_checks = getattr(self, "_time_in_checks", 0.0)
        time_in_sync = getattr(self, "_time_in_sync", 0.0)
        if total_time <= 0:
            return
        self.logger.info(
            "Timing summary: convergence checks took "
            f"{time_in_checks:.2f}s ({100 * time_in_checks / total_time:.1f}% of "
            f"total) / backend syncs took {time_in_sync:.2f}s "
            f"({100 * time_in_sync / total_time:.1f}% of total) / total "
            f"run time {total_time:.2f}s"
        )

    def __call__(self, nwalkers=4, niter=1000, burnin=500, check_every=100, thin_by=10,
        vectorize=False, moves=None, save_fn=None, local_scratch_dir=None, nchains=1,
        convergence_crit=0.05, initial_positions=None, seed=0, init_method="prior",
        save_every=None, convergence_burnin=0.2, checks_passed=2, min_ess=None):
        """Run the MCMC sampler

        Args:
            nwalkers (int, optional): number of walkers. Defaults to 4.
            niter (int, optional): number of stored iterations per chain.
            burnin (int, optional): number of initial warm-up steps to run before
                the stored chain. Unlike earlier versions, burn-in steps are now
                *kept* in the saved chain (so they can be inspected, e.g. via
                ``Chain.plot_trace``); the number of burn-in steps is recorded as
                HDF5 metadata (``n_burnin``) so ``Chain.load`` can auto-discard
                them by default. Only run once, on a fresh (non-resumed) chain.
            check_every (int, optional): number of steps between convergence
                checks (and, unless ``save_every`` is given, between syncs of the
                HDF5 backend to ``save_fn``).
            save_every (int, optional): number of steps between syncs of the
                (local) HDF5 backend to its final destination ``save_fn``,
                decoupled from ``check_every``. Defaults to ``check_every``.
                Note: regardless of this setting, the *local* HDF5 backend
                written by ``emcee`` is still appended to once per ``thin_by``
                physical steps; ``save_every``/``check_every`` only control how
                often that local file is copied to ``save_fn`` (and when
                convergence is checked).
            convergence_crit (float, optional): maximum allowed value of
                ``R_hat - 1`` before the chains are considered converged.
                Ignored for the default single-chain autocorrelation check.
            convergence_burnin (float or int, optional): additional fraction (if
                ``0 < convergence_burnin < 1``) or number of steps (if
                ``>= 1``) discarded from the *front of the chain currently
                available* (i.e. after ``burnin``), re-evaluated at every
                convergence check, purely for computing convergence diagnostics.
                This chain-check-only burn-in is never removed from the stored
                chain. Defaults to ``0.2`` (20% of steps since the end of
                ``burnin``).
            checks_passed (int, optional): number of consecutive successful
                convergence checks required before stopping, to avoid stopping
                on a single noisy/lucky check. Defaults to 2.
            min_ess (float, optional): if given, additionally require the
                effective sample size of the posterior mean to reach this
                value before declaring convergence. It is estimated on the
                walker-averaged time series of each ensemble (see
                ``_walker_mean_ess``), i.e. it is comparable to the ESS
                reported by NUTS. When set, it replaces the per-walker
                autocorrelation-time criteria.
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
        if save_every is not None and save_every < 1:
            raise ValueError("save_every must be at least 1")
        if checks_passed < 1:
            raise ValueError("checks_passed must be at least 1")
        if not np.isfinite(convergence_crit) or convergence_crit < 0:
            raise ValueError("convergence_crit must be finite and non-negative")
        if convergence_burnin < 0:
            raise ValueError("convergence_burnin must be non-negative")
        if save_fn is not None:
            save_fn = os.fspath(save_fn)
        save_every = check_every if save_every is None else save_every

        ndim = len(self.priors.keys()) - len(self.fixed_parameters.keys())
        self.convergence_crit = convergence_crit
        self.convergence_burnin = convergence_burnin
        self.checks_passed = checks_passed
        self.min_ess = min_ess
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
                initial, nwalkers, ndim, niter, burnin, check_every, save_every,
                thin_by, vectorize, moves, save_fn, local_scratch_dir,
            )

        if initial.shape != (nchains, nwalkers, ndim):
            raise ValueError(
                "initial_positions must have shape "
                f"{(nchains, nwalkers, ndim)} when nchains > 1"
            )
        if not np.all(np.isfinite(initial)):
            raise ValueError("initial_positions must contain only finite values")

        return self._run_multiple_chains(
            initial, nwalkers, ndim, niter, burnin, check_every, save_every,
            thin_by, vectorize, moves, save_fn, local_scratch_dir, convergence_crit,
        )

    def _run_single_chain(
        self, initial, nwalkers, ndim, niter, burnin, check_every, save_every,
        thin_by, vectorize, moves, save_fn, local_scratch_dir,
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
        self._time_in_checks = 0.0
        self._time_in_sync = 0.0
        run_start = time.perf_counter()
        if resume:
            self.n_burnin = self._read_burnin_metadata(local_fn)
            state = initial
        elif (burnin is not None) and (burnin > 0):
            self.logger.info('Running burn-in (kept in the stored chain).')
            state = self.sampler.run_mcmc(initial, burnin, progress=False, store=True)
            self.n_burnin = burnin
            self._write_burnin_metadata(local_fn, self.n_burnin)
        else:
            state = initial
            self.n_burnin = 0
        self.old_tau = np.inf
        n_passed = 0
        try:
            for sample in self.sampler.sample(state, iterations=niter, progress=False, store=True, thin_by=thin_by):
                iteration = self.sampler.iteration
                do_check = (iteration % check_every) == 0
                do_save = (iteration % save_every) == 0
                if not (do_check or do_save):
                    continue
                converged = False
                if do_check:
                    t0 = time.perf_counter()
                    converged, tau, ess = self.check_convergence()
                    dt_check = time.perf_counter() - t0
                    self._time_in_checks += dt_check
                    accept = 100 * np.mean(self.sampler.acceptance_fraction)
                    least_converged = 100 * np.max(np.abs(self.old_tau - tau) / tau)
                    self.logger.info(
                        f"Iteration {iteration} / Acceptance rate {accept:.2f}% / "
                        f"Max. autocorr. {np.max(tau):.2f} / Least converged "
                        f"{least_converged:.2f}% / Min. ESS {np.min(ess):.1f} / "
                        f"check took {dt_check:.2f}s"
                    )
                    self.old_tau = tau
                    n_passed = n_passed + 1 if converged else 0
                if do_save:
                    t0 = time.perf_counter()
                    self._sync_backend(local_fn, save_fn)
                    dt_sync = time.perf_counter() - t0
                    self._time_in_sync += dt_sync
                    self.logger.info(f"Iteration {iteration} / backend sync took {dt_sync:.2f}s")
                if do_check and converged and n_passed >= self.checks_passed:
                    self.logger.info(f"Converged ({n_passed} consecutive passing checks)")
                    break
        finally:
            self._sync_backend(local_fn, save_fn)
            self._log_timing_summary(time.perf_counter() - run_start)
        return self.sampler


    def _run_multiple_chains(
        self, initial, nwalkers, ndim, niter, burnin, check_every, save_every,
        thin_by, vectorize, moves, save_fn, local_scratch_dir, convergence_crit,
    ):
        log_prob_fn = self.log_probability_batch if vectorize else self.log_probability
        samplers = []
        states = []
        backend_paths = []
        final_paths = []
        resumed_flags = []
        for chain_index in range(len(initial)):
            chain_save_fn = (
                f"{save_fn}.chain_{chain_index:03d}" if save_fn is not None else None
            )
            local_fn = (
                self._get_local_backend_path(chain_save_fn, local_scratch_dir)
                if chain_save_fn is not None else None
            )
            # Determine resume status before any backend/metadata file is
            # created on disk, since creating it would otherwise make a
            # fresh run look like a resumed one.
            resume = chain_save_fn is not None and os.path.exists(chain_save_fn)
            resumed_flags.append(resume)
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
        self._time_in_checks = 0.0
        self._time_in_sync = 0.0
        run_start = time.perf_counter()
        any_resumed = any(resumed_flags)
        if any_resumed:
            self.n_burnin = self._read_burnin_metadata(backend_paths[0])
        else:
            self.n_burnin = burnin if (burnin and burnin > 0) else 0
        try:
            with ThreadPoolExecutor(max_workers=len(samplers)) as executor:
                burnin_futures = []
                for sampler, state in zip(samplers, states):
                    if burnin and burnin > 0 and sampler.iteration == 0:
                        burnin_futures.append(
                            executor.submit(
                                sampler.run_mcmc, state, burnin, progress=False,
                                store=True,
                            )
                        )
                    else:
                        burnin_futures.append(None)
                for index, future in enumerate(burnin_futures):
                    if future is not None:
                        states[index] = future.result()
                        self._write_burnin_metadata(backend_paths[index], self.n_burnin)

                n_passed = 0
                converged = False
                completed = 0
                while completed < niter and not converged:
                    steps = min(
                        check_every - (completed % check_every),
                        save_every - (completed % save_every),
                        niter - completed,
                    )
                    futures = [
                        executor.submit(
                            sampler.run_mcmc, state, steps, progress=False,
                            store=True, thin_by=thin_by,
                        )
                        for sampler, state in zip(samplers, states)
                    ]
                    states = [future.result() for future in futures]
                    completed += steps

                    do_check = (completed % check_every == 0) or completed == niter
                    do_save = (completed % save_every == 0) or completed == niter
                    if do_save:
                        t0 = time.perf_counter()
                        self._sync_all_backends(backend_paths, final_paths)
                        dt_sync = time.perf_counter() - t0
                        self._time_in_sync += dt_sync
                        self.logger.info(f"Iteration {completed} / backend sync took {dt_sync:.2f}s")
                    if not do_check:
                        continue
                    t0 = time.perf_counter()
                    converged, rhat, ensembles_mixed = self.check_gelman_rubin(convergence_crit)
                    dt_check = time.perf_counter() - t0
                    self._time_in_checks += dt_check
                    n_passed = n_passed + 1 if converged else 0
                    self.logger.info(
                        f"Iteration {completed} / max. R_hat - 1 "
                        f"{np.max(rhat):.4f} / threshold {convergence_crit:.4f} / "
                        f"ensembles individually mixed: {ensembles_mixed} / "
                        f"check took {dt_check:.2f}s"
                    )
                    if converged and n_passed >= self.checks_passed:
                        self.logger.info(f"Chains converged ({n_passed} consecutive passing checks)")
                        break
                    converged = False
        finally:
            self._sync_all_backends(backend_paths, final_paths)
            self._log_timing_summary(time.perf_counter() - run_start)
        return samplers


    def _sync_all_backends(self, local_paths, final_paths):
        for local_fn, save_fn in zip(local_paths, final_paths):
            self._sync_backend(local_fn, save_fn)

    def check_convergence(
        self, stop_factor=100, relative_diff=0.01, convergence_crit=None
    ):
        if len(getattr(self, "samplers", [])) > 1:
            converged, rhat, _ = self.check_gelman_rubin(convergence_crit)
            return converged, rhat, None
        n_burnin = getattr(self, "n_burnin", 0)
        discard = self._convergence_discard(self.sampler.iteration, n_burnin)
        tau = self.sampler.get_autocorr_time(discard=discard, tol=0)
        n_used = self.sampler.iteration - discard
        min_ess = getattr(self, "min_ess", None)
        if min_ess is None:
            cond1 = np.all(tau * stop_factor < n_used)
            cond2 = np.all(np.abs(self.old_tau - tau) / tau < relative_diff)
            ess = n_used / tau
            converged = bool(cond1 and cond2)
        else:
            ess = self._walker_mean_ess([self.sampler.get_chain(discard=discard)])
            converged = bool(np.min(ess) >= min_ess)
        return converged, tau, ess

    @staticmethod
    def _walker_mean_ess(chains):
        """Per-parameter ESS of the posterior mean, comparable to NUTS' ``n_eff``.

        ``chains`` is a list of arrays ``(steps, walkers, ndim)``, one per
        independent ensemble. Walkers of an ensemble are coupled, so the ESS is
        estimated on the walker-averaged series (one per ensemble) with NumPyro's
        estimator: ``MCSE^2 = var(walker mean) / ESS_mean`` and
        ``ESS = var(theta) / MCSE^2``.
        """
        from numpyro.diagnostics import effective_sample_size
        nsteps = min(len(c) for c in chains)
        x = np.stack([c[-nsteps:] for c in chains])  # (ens, step, walker, ndim)
        if nsteps < 4:
            return np.zeros(x.shape[-1])
        wmean = x.mean(axis=2)  # (ens, step, ndim)
        ess_mean = np.atleast_1d(effective_sample_size(wmean))
        var_theta = x.reshape(-1, x.shape[-1]).var(axis=0)
        var_mean = wmean.reshape(-1, x.shape[-1]).var(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ess = np.where(var_mean > 0, ess_mean * var_theta / var_mean, np.inf)
        return ess

    def check_gelman_rubin(self, convergence_crit=None):
        """Return convergence status and per-parameter ``R_hat - 1``.

        Each independent ensemble is treated as one chain, pooling its walkers
        into that chain's sample axis for the cross-ensemble Gelman-Rubin test.
        In addition, each ensemble's own autocorrelation time/effective sample
        size is checked individually (as in the single-chain case): this
        catches the case where several ensembles agree with each other (good
        R_hat) while none of them has individually mixed, e.g. because they are
        all stuck in the same local mode.
        """
        if not hasattr(self, "samplers") or len(self.samplers) < 2:
            raise ValueError("Gelman-Rubin convergence requires at least two chains")
        if convergence_crit is None:
            convergence_crit = self.convergence_crit
        n_burnin = getattr(self, "n_burnin", 0)
        min_ess = getattr(self, "min_ess", None)

        chain_samples = []
        raw_chains = []
        ensembles_mixed = True
        for sampler in self.samplers:
            discard = self._convergence_discard(sampler.iteration, n_burnin)
            samples = sampler.get_chain(discard=discard)
            raw_chains.append(samples)
            chain_samples.append(samples.reshape(-1, samples.shape[-1]))
            n_used = sampler.iteration - discard
            if n_used < 2:
                ensembles_mixed = False
                continue
            if min_ess is None:
                tau = sampler.get_autocorr_time(discard=discard, tol=0)
                ensembles_mixed &= bool(np.all(tau * 100 < n_used))
        if min_ess is not None:
            if min(len(c) for c in raw_chains) < 4:
                ensembles_mixed = False
            else:
                ess = self._walker_mean_ess(raw_chains)
                ensembles_mixed = bool(np.min(ess) >= min_ess)
                self.logger.info(f'Walker-mean ESS (all ensembles): min {np.min(ess):.1f}, per parameter {np.round(ess, 1)}.')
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
        cross_ensemble_converged = bool(np.all(rhat_minus_one <= convergence_crit))
        converged = cross_ensemble_converged and ensembles_mixed
        return converged, rhat_minus_one, ensembles_mixed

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
