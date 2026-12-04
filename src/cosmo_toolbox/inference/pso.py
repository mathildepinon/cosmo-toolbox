import os
import time
import logging
import numpy as np
from typing import Dict, Optional
from collections.abc import Iterable
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

from bacco.inference.pso import global_PSO


_FORK_PROFILER = None


def _run_start(kwargs):
    # Runs in a forked worker: the profiler (and its possibly unpicklable theory model) is inherited, not pickled.
    return _FORK_PROFILER._minimize_one(**kwargs)


class PSOProfiler:
    def __init__(
        self,
        observation=None,
        precision_matrix=None,
        theory_model=None,
        ranges: Optional[Dict[str, tuple]] = {},
        labels: Dict[str, str] = {},
        fixed_params: Dict[str, float] = {},
        start: Dict[str, float] = None,
        npoints: int = 10,
        pso_params: Dict[str, float] = None,
        initial_pos: str = 'latin_hypercube',
        initial_vel: str = 'random',
        max_speed: float = 0.5,
        bound_correct_method: str = 'reflect',
        reflect_param: float = 0.5,
    ):
        """PSO-based profiler, wrapping `bacco.inference.pso.global_PSO`.

        Args:
            observation (np.array, optional): observed data vector. Can be omitted (e.g. when only
                inspecting a saved swarm via `PSOProfiler.load`), but is required to call `minimize`.
            precision_matrix (np.array, optional): inverse covariance matrix of the observation. Same
                caveat as `observation`.
            theory_model (callable or list of callables, optional): model(s) returning a prediction
                given input parameters. Same caveat as `observation`; can be set later via
                `set_theory_model`.
            ranges (Dict[str, tuple], optional): hard boundaries of the varied parameters, used as the PSO search box. Defaults to {}.
            labels (Dict[str, str], optional): mapping of all (varied + fixed) parameter names to their labels, in model order. Defaults to {}.
            fixed_params (Dict[str, float], optional): parameters to keep fixed to a given value. Defaults to {}.
            start (Dict[str, float], optional): starting position for all particles. If None, particles are initialized following `initial_pos`. Defaults to None.
            npoints (int, optional): number of particles in the swarm. Defaults to 10.
            pso_params (Dict[str, float], optional): PSO hyperparameters `c1` (cognitive), `c2` (social) and `w` (inertia). Defaults to `{'c1': 0.5, 'c2': 0.3, 'w': 0.9}`.
            initial_pos (str or np.array, optional): initial particle positions, `'random'`, `'latin_hypercube'`, or an explicit array. Ignored if `start` is provided. Defaults to `'latin_hypercube'`.
            initial_vel (str or np.array, optional): initial particle velocities, `'random'` or an explicit array. Defaults to `'random'`.
            max_speed (float or np.array, optional): maximum particle speed, in units of the box length per axis (a single fraction, or one fraction per axis). Defaults to 0.5.
            bound_correct_method (str, optional): boundary correction method, `'reflect'` or `'border'`. Defaults to `'reflect'`.
            reflect_param (float, optional): velocity damping factor applied when particles are reflected off a boundary. Defaults to 0.5.
        """
        self.set_theory_model(theory_model)
        self.fixed_params = fixed_params
        self.varied_params = [param for param in labels.keys() if param not in fixed_params.keys()]
        self.observation = observation
        self.ranges = ranges
        self.labels = labels
        self.precision_matrix = precision_matrix
        self.ndof = len(self.observation) - len(self.varied_params) if observation is not None else None
        self.start = start
        self.npoints = npoints
        self.pso_params = pso_params if pso_params is not None else {'c1': 0.5, 'c2': 0.3, 'w': 0.9}
        self.initial_pos = initial_pos
        self.initial_vel = initial_vel
        self.max_speed = max_speed
        self.bound_correct_method = bound_correct_method
        self.reflect_param = reflect_param
        self.logger = logging.getLogger('PSOProfiler')
        self.logger.info('Initializing PSOProfiler.')
        self.logger.info(f'Free parameters: {self.varied_params}')
        self.logger.info(f'Fixed parameters: {[key for key in labels.keys() if key in fixed_params.keys()]}')

        self.bounds = np.array([self.ranges[param] for param in self.varied_params], dtype=float)
        self.pso = None

    def set_theory_model(self, theory_model):
        """Set (or replace) the theory model(s) used to compute predictions.

        Useful after `PSOProfiler.load(filename)` without a `theory_model` (it is not stored on
        disk), before calling `minimize`.

        Args:
            theory_model (callable or list of callables): model(s) returning a prediction given input parameters.
        """
        self.theory_model = theory_model if isinstance(theory_model, Iterable) else [theory_model]

    def get_start(self):
        """Build the initial particle positions.

        Returns:
            str or np.array: `initial_pos` if no `start` was given, otherwise an array of shape
                `(npoints, ndim)` with every particle initialized at `start`.
        """
        if self.start is None:
            return self.initial_pos
        start = np.array([self.start[param] for param in self.varied_params])
        return np.tile(start, (self.npoints, 1))

    def _minimize_one(self, niter=100, backup_fname=None, backup_frequency=10, vectorize=False, verbose=None, pso=None):
        t0 = time.time()
        resume = (backup_fname is not None) and os.path.isfile(backup_fname)
        if pso is not None:
            self.logger.info('Resuming PSO from an already loaded swarm state.')
        elif resume:
            pso = global_PSO(backup_name=backup_fname)
            self.logger.info(f'Resuming PSO from {backup_fname}.')
        else:
            pso = global_PSO(
                bounds=self.bounds,
                params=self.pso_params,
                npoints=self.npoints,
                initial_pos=self.get_start(),
                initial_vel=self.initial_vel,
                max_speed=self.max_speed,
                par_names=self.varied_params,
            )
        pso.run(
            self.log_likelihood_pso,
            niter=niter,
            bound_correct_method=self.bound_correct_method,
            reflect_param=self.reflect_param,
            backup_fname=backup_fname,
            backup_frequency=backup_frequency,
            vectorize=vectorize,
            verbose=verbose,
        )
        self.logger.info(f'Minimization took {time.time() - t0:.2f} s.')
        if self.ndof is not None:
            self.logger.info(f"$\\chi^2$/$n_\\mathrm{{dof}}$ = {pso.swarm['val_bglobal']:.1f} / {self.ndof:.0f} = {pso.swarm['val_bglobal']/self.ndof:.1f}")
        else:
            self.logger.info(f"$\\chi^2$ = {pso.swarm['val_bglobal']:.1f}")
        return pso

    def minimize(self, niter=100, nstart=1, backup_fname=None, backup_frequency=10, vectorize=False, verbose=None, resume=True, parallel=False, nproc=None):
        """Run the PSO minimization, optionally from several independent swarms.

        Args:
            niter (int, optional): number of PSO iterations. Defaults to 100.
            nstart (int, optional): number of independent swarms to run; the best one is kept. Defaults to 1.
            backup_fname (str, optional): file to checkpoint/resume the swarm state. If it already exists, the run
                is resumed from it. Defaults to None.
            backup_frequency (int, optional): number of iterations between checkpoints. Defaults to 10.
            vectorize (bool, optional): whether to evaluate the whole swarm at once (`log_likelihood` must support
                a batch of parameters). Defaults to False.
            verbose (bool, optional): whether to log progress every iteration. Defaults to None (uses the logger level).
            resume (bool, optional): if `nstart == 1` and this instance already holds a swarm (e.g. after
                `PSOProfiler.load`), continue optimizing it instead of starting a new one. Defaults to True.
            parallel (bool, optional): if `nstart > 1`, run the independent swarms in parallel processes
                (fork start method, Linux/macOS only). Beware of CPU oversubscription if `theory_model` is itself
                multi-threaded. Defaults to False.
            nproc (int, optional): number of worker processes when `parallel=True`. Defaults to `nstart`.

        Returns:
            list[dict]: one entry per swarm, each with `'bestfit'`, `'fval'` and the `global_PSO` object.
        """
        if self.observation is None or self.precision_matrix is None or any(m is None for m in self.theory_model):
            raise RuntimeError(
                'PSOProfiler is missing observation/precision_matrix/theory_model (e.g. this '
                'instance came from PSOProfiler.load without them). Set them, e.g. via '
                'set_theory_model, before calling minimize().'
            )
        def start_kwargs(i):
            fname = backup_fname if nstart == 1 else backup_fname and f'{backup_fname}.{i}'
            initial_pso = self.pso if (resume and nstart == 1 and i == 0 and self.pso is not None) else None
            return dict(
                niter=niter, backup_fname=fname, backup_frequency=backup_frequency,
                vectorize=vectorize, verbose=verbose, pso=initial_pso,
            )

        if parallel and nstart > 1:
            global _FORK_PROFILER
            _FORK_PROFILER = self
            nproc = min(nproc or nstart, nstart)
            self.logger.info(f'Running {nstart} swarms in parallel on {nproc} processes.')
            try:
                with ProcessPoolExecutor(max_workers=nproc, mp_context=mp.get_context('fork')) as executor:
                    psos = list(executor.map(_run_start, [start_kwargs(i) for i in range(nstart)]))
            finally:
                _FORK_PROFILER = None
        else:
            psos = [self._minimize_one(**start_kwargs(i)) for i in range(nstart)]

        profiles = []
        for i, pso in enumerate(psos):
            profiles.append({
                'bestfit': dict(zip(self.varied_params, pso.swarm['pos_bglobal'])),
                'fval': pso.swarm['val_bglobal'],
                'pso': pso,
            })
            self.logger.info(f'Swarm {i+1}/{nstart}: best chi2 = {profiles[-1]["fval"]}')
        best = sorted(profiles, key=lambda x: x['fval'])[0]
        self.pso = best['pso']
        self.bestfit = best['bestfit']
        self.fval = best['fval']
        self.errors = dict(zip(self.varied_params, np.std(self.pso.swarm['pos'], axis=0)))
        return profiles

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

    def fill_params_batch(self, thetas):
        """Fill a batch of parameter vectors to include fixed parameters

        Args:
            thetas (np.array): input parameters, of shape (nbatch, nvaried)

        Returns:
            np.array: filled parameters, of shape (nbatch, nparams)
        """
        all_params = np.array(list(self.labels.keys()))
        filled_params = np.ones((len(thetas), len(all_params)))
        is_fixed = np.isin(all_params, list(self.fixed_params.keys()))
        filled_params[..., is_fixed] = np.array([self.fixed_params[param] for param in all_params[is_fixed]])
        filled_params[..., ~is_fixed] = thetas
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
        """Log likelihood function (returned as a cost to be minimized, i.e. 0.5 * chi2)

        Args:
            theta (np.array): input parameters

        Returns:
            float or np.array: log likelihood(s)
        """
        theta = np.asarray(theta)
        params = self.fill_params_batch(theta) if len(theta.shape) > 1 else self.fill_params(theta)
        prediction = self.get_model_prediction(params)
        diff = self.observation - prediction
        if len(theta.shape) > 1:
            return np.array([0.5 * diff[i] @ self.precision_matrix @ diff[i].T for i in range(len(theta))])
        return 0.5 * diff @ self.precision_matrix @ diff.T

    def log_likelihood_pso(self, theta, *args):
        """Wrapper of `log_likelihood` matching the `f(param, *func_argv)` signature expected by `global_PSO.run`."""
        return self.log_likelihood(theta)

    def save(self, filename):
        """Save the current swarm state, using bacco's own `global_PSO.save` (hdf5 backup, the
        same format written periodically via `minimize(..., backup_fname=...)`). A small amount of
        extra metadata (`labels`, `fixed_params`, `ranges`) is bundled into the same file so that
        `PSOProfiler.load` can reconstruct those without the caller having to repeat them; the
        parts that cannot be serialized (`observation`, `precision_matrix`, `theory_model`) are not
        stored and must be supplied again to resume minimization.

        Args:
            filename (str): output filename.
        """
        if self.pso is None:
            raise RuntimeError('No swarm to save yet: call minimize() first.')
        self.pso.save(filename, extra={
            'labels': self.labels,
            'fixed_params': self.fixed_params,
            'ranges': self.ranges,
        })

    @classmethod
    def load(cls, filename, observation=None, precision_matrix=None, theory_model=None,
              labels=None, fixed_params=None, ranges=None, **kwargs):
        """Load a PSO backup file (as produced by `save`, or a plain `bacco.inference.pso.global_PSO`
        backup) into a `PSOProfiler`.

        This is flexible in two ways:
            - called with just `filename`, it returns a `PSOProfiler` populated with the swarm and
              best-fit information, useful to inspect results without needing to resume anything.
            - called with `observation`, `precision_matrix` and `theory_model` also supplied (the
              pieces that cannot be saved/reconstructed from the backup), the returned instance is
              ready to keep minimizing via `.minimize(...)` (default `resume=True`, `nstart=1`).

        Args:
            filename (str): input backup filename, as produced by `save` (or bacco's own
                `global_PSO.save`).
            observation (np.array, optional): observed data vector, required to resume minimization.
            precision_matrix (np.array, optional): inverse covariance matrix, required to resume minimization.
            theory_model (callable or list of callables, optional): model(s) used to compute
                predictions, required to resume minimization. Can also be set afterwards via
                `set_theory_model`.
            labels (Dict[str, str], optional): overrides the labels embedded in the file (or the
                generic ones synthesized from the swarm's parameter names, if none were embedded).
            fixed_params (Dict[str, float], optional): overrides the fixed parameters embedded in
                the file (or `{}` if none were embedded).
            ranges (Dict[str, tuple], optional): overrides the ranges embedded in the file (or the
                ones synthesized from the swarm's bounds, if none were embedded).
            **kwargs: any other `PSOProfiler.__init__` argument to override (e.g. `bound_correct_method`).

        Returns:
            PSOProfiler: a new instance with the swarm state restored, and `bestfit`/`fval`/`errors`
                populated from it.
        """
        pso = global_PSO(backup_name=filename)
        extra = getattr(pso, 'extra', None) or {}

        par_names = pso.par_names if pso.par_names is not None else [f'p{i}' for i in range(pso.ndim)]
        labels = labels if labels is not None else extra.get('labels', {p: p for p in par_names})
        fixed_params = fixed_params if fixed_params is not None else extra.get('fixed_params', {})
        ranges = ranges if ranges is not None else extra.get(
            'ranges', {p: tuple(b) for p, b in zip(par_names, pso.bounds)}
        )

        # Recover a per-axis max_speed fraction, consistent with what __init__ expects, from the
        # absolute values stored in the backup.
        box_size = pso.bounds[:, 1] - pso.bounds[:, 0]
        max_speed = pso.max_speed / box_size

        init_kwargs = dict(
            observation=observation,
            precision_matrix=precision_matrix,
            theory_model=theory_model,
            ranges=ranges,
            labels=labels,
            fixed_params=fixed_params,
            npoints=pso.npoints,
            pso_params=pso.params,
            max_speed=max_speed,
        )
        init_kwargs.update(kwargs)
        self = cls(**init_kwargs)

        self.pso = pso
        self.bestfit = dict(zip(self.varied_params, pso.swarm['pos_bglobal']))
        self.fval = pso.swarm['val_bglobal']
        self.errors = dict(zip(self.varied_params, np.std(pso.swarm['pos'], axis=0)))
        self.logger.info(f'Loaded PSOProfiler from {filename}, resuming after {len(pso.swarm["cost_histo"])} iterations.')
        return self
