import os
import time
import logging
import numpy as np
from typing import Dict, Optional
from collections.abc import Iterable

from bacco.inference.pso import global_PSO


class PSOProfiler:
    def __init__(
        self,
        observation,
        precision_matrix,
        theory_model,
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
            observation (np.array): observed data vector.
            precision_matrix (np.array): inverse covariance matrix of the observation.
            theory_model (callable or list of callables): model(s) returning a prediction given input parameters.
            ranges (Dict[str, tuple], optional): hard boundaries of the varied parameters, used as the PSO search box. Defaults to {}.
            labels (Dict[str, str], optional): mapping of all (varied + fixed) parameter names to their labels, in model order. Defaults to {}.
            fixed_params (Dict[str, float], optional): parameters to keep fixed to a given value. Defaults to {}.
            start (Dict[str, float], optional): starting position for all particles. If None, particles are initialized following `initial_pos`. Defaults to None.
            npoints (int, optional): number of particles in the swarm. Defaults to 10.
            pso_params (Dict[str, float], optional): PSO hyperparameters `c1` (cognitive), `c2` (social) and `w` (inertia). Defaults to `{'c1': 0.5, 'c2': 0.3, 'w': 0.9}`.
            initial_pos (str or np.array, optional): initial particle positions, `'random'`, `'latin_hypercube'`, or an explicit array. Ignored if `start` is provided. Defaults to `'latin_hypercube'`.
            initial_vel (str or np.array, optional): initial particle velocities, `'random'` or an explicit array. Defaults to `'random'`.
            max_speed (float, optional): maximum particle speed, in units of the box length per axis. Defaults to 0.5.
            bound_correct_method (str, optional): boundary correction method, `'reflect'` or `'border'`. Defaults to `'reflect'`.
            reflect_param (float, optional): velocity damping factor applied when particles are reflected off a boundary. Defaults to 0.5.
        """
        self.theory_model = theory_model if isinstance(theory_model, Iterable) else [theory_model]
        self.fixed_params = fixed_params
        self.varied_params = [param for param in labels.keys() if param not in fixed_params.keys()]
        self.observation = observation
        self.ranges = ranges
        self.labels = labels
        self.precision_matrix = precision_matrix
        self.ndof = len(self.observation) - len(self.varied_params)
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

    def _minimize_one(self, niter=100, backup_fname=None, backup_frequency=10, vectorize=False, verbose=None):
        t0 = time.time()
        resume = (backup_fname is not None) and os.path.isfile(backup_fname)
        if resume:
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
        self.logger.info(f"$\\chi^2$/$n_\\mathrm{{dof}}$ = {pso.swarm['val_bglobal']:.1f} / {self.ndof:.0f} = {pso.swarm['val_bglobal']/self.ndof:.1f}")
        return pso

    def minimize(self, niter=100, nstart=1, backup_fname=None, backup_frequency=10, vectorize=False, verbose=None):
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

        Returns:
            list[dict]: one entry per swarm, each with `'bestfit'`, `'fval'` and the `global_PSO` object.
        """
        profiles = []
        for i in range(nstart):
            fname = backup_fname if nstart == 1 else backup_fname and f'{backup_fname}.{i}'
            pso = self._minimize_one(
                niter=niter, backup_fname=fname, backup_frequency=backup_frequency,
                vectorize=vectorize, verbose=verbose,
            )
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
        """Save the best-fit results to a `.npy` file.

        Args:
            filename (str): output filename.
        """
        result = {
            "values": self.bestfit,
            "errors": self.errors,
            "fixed_params": self.fixed_params,
            "fval": self.fval,
            "labels": self.labels,
            "ranges": self.ranges,
            "pso_params": self.pso_params,
            "pos_histo": self.pso.swarm['pos_histo'],
            "val_histo": self.pso.swarm['val_histo'],
            "cost_histo": np.array(self.pso.swarm['cost_histo']),
        }
        result['params'] = dict(result['values'])
        result['params'].update(self.fixed_params)
        np.save(filename, result)

    def load(self, filename):
        """Load previously saved best-fit results.

        Args:
            filename (str): input filename, as produced by `save`.

        Returns:
            dict: the loaded results.
        """
        data = np.load(filename, allow_pickle=True).item()
        self.bestfit = data['values']
        self.errors = data['errors']
        self.fixed_params = data['fixed_params']
        self.fval = data['fval']
        self.labels = data['labels']
        self.ranges = data.get('ranges', self.ranges)
        self.pso_params = data.get('pso_params', self.pso_params)
        return data
