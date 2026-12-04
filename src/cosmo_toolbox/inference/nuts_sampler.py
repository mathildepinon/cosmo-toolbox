from collections.abc import Iterable
import json
from typing import Dict, Optional

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from jax import random
import numpyro
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS, init_to_median, init_to_uniform
from numpyro.infer.util import log_density

from .base import BaseSampler


class NutsSampler(BaseSampler):
    """NUTS (HMC) sampler built on NumPyro.

    Similar constructor to EmceeSampler, with two requirements:
    - ``theory_model`` must be JAX-traceable and accept a dict {name: value}
      (e.g. ``ShameModelJax``);
    - ``priors`` must be numpyro distributions
      (``BasePrior.load_prior(..., stats_module='numpyro.distributions')``).
    """

    def __init__(
        self,
        observation,
        precision_matrix,
        theory_model,
        priors,
        ranges: Optional[Dict[str, tuple]] = {},
        labels: Dict[str, str] = {},
        fixed_parameters: Dict[str, float] = {}
    ):
        super().__init__(observation, precision_matrix, theory_model, priors, ranges, labels,
                         fixed_parameters)
        self.logger.info('Initializing NutsSampler.')
        self.theory_model = theory_model if isinstance(theory_model, Iterable) else [theory_model]
        # data and precision are constants of the model: convert once, outside any traced code
        self.observation = jnp.asarray(observation)
        self.precision_matrix = jnp.asarray(precision_matrix)
        self.free_priors = {name: dist for name, dist in priors.items() if name not in self.fixed_parameters}

    def get_model_prediction(self, params):
        """Concatenate the predictions of all theory models. ``params`` is a dict of (traced) values."""
        return jnp.concatenate([model(params) for model in self.theory_model], axis=-1)

    def numpyro_model(self):
        """The NumPyro model: priors + emulator bounds + Gaussian likelihood.

        NumPyro traces this function; the Python loops over parameter names are static
        and only the sampled values are traced.
        """
        params = dict(self.fixed_parameters)
        for name, dist in self.free_priors.items():
            params[name] = numpyro.sample(name, dist)

        # hard wall outside the emulator's training bounds (same -inf as EmceeSampler)
        for i, model in enumerate(self.theory_model):
            if hasattr(model, 'in_bounds'):
                numpyro.factor(f'bounds_{i}', jnp.where(model.in_bounds(params), 0.0, -jnp.inf))

        diff = self.observation - self.get_model_prediction(params)
        numpyro.factor('log_likelihood', -0.5 * diff @ self.precision_matrix @ diff)

    def __call__(
        self,
        num_warmup=500,
        num_samples=1000,
        num_chains=1,
        target_accept_prob=0.9,
        max_tree_depth=10,
        seed=0,
        init_method="median",
        chain_method="sequential",
        progress_bar=True,
        save_fn=None,
    ):
        """Run NUTS in memory and retain the MCMC object and diagnostics.

        ``num_samples`` counts post-warmup draws per chain. The default
        sequential chain method works without multiple JAX devices. If
        ``save_fn`` is supplied, write a new HDF5 file after sampling.
        """
        if init_method == "median":
            init_strategy = init_to_median()
        elif init_method == "uniform":
            init_strategy = init_to_uniform()
        else:
            raise ValueError(f"Unsupported initialization method: {init_method}")

        kernel = NUTS(
            self.numpyro_model,
            init_strategy=init_strategy,
            target_accept_prob=target_accept_prob,
            max_tree_depth=max_tree_depth,
        )
        mcmc = MCMC(
            kernel,
            num_warmup=num_warmup,
            num_samples=num_samples,
            num_chains=num_chains,
            chain_method=chain_method,
            progress_bar=progress_bar,
        )
        mcmc.run(random.PRNGKey(seed), extra_fields=("potential_energy",))

        samples = mcmc.get_samples(group_by_chain=True)
        extra_fields = mcmc.get_extra_fields(group_by_chain=True)
        divergences = int(jnp.sum(extra_fields["diverging"]))
        if num_samples >= 4:
            diagnostics = summary(samples, group_by_chain=True)
            for name, stats in diagnostics.items():
                self.logger.info("%s: n_eff=%s, r_hat=%s", name, stats["n_eff"], stats["r_hat"])
        else:
            diagnostics = None
            self.logger.warning("At least four draws per chain are needed for ESS and R-hat.")
        if num_chains < 2:
            self.logger.warning("Run multiple chains to assess between-chain convergence with R-hat.")
        self.logger.info("NUTS divergences: %d", divergences)
        self.mcmc = mcmc
        self.diagnostics = {"summary": diagnostics, "divergences": divergences}
        if save_fn is not None:
            self.save_chain(save_fn)
        return mcmc

    def get_chain(self, flat=False, discard=0, thin=1):
        """Return retained draws and log joint density in physical coordinates.

        Non-flat samples are ordered (draw, chain, parameter), with parameters
        in free-prior insertion order. Log densities are recomputed using the
        model, so conversion requires additional evaluations.
        """
        if not hasattr(self, "mcmc"):
            raise RuntimeError("Run the sampler before requesting its chain.")
        if discard < 0 or thin < 1:
            raise ValueError("discard must be non-negative and thin must be positive.")
        names = list(self.free_priors)
        samples = self.mcmc.get_samples(group_by_chain=True)
        selected = {name: samples[name][:, discard::thin] for name in names}
        if any(value.ndim != 2 for value in selected.values()):
            raise ValueError("Chain conversion currently supports scalar parameters only.")
        if not names or selected[names[0]].shape[1] == 0:
            raise ValueError("No retained samples to convert.")

        # NumPyro's potential energy includes unconstraining Jacobians.
        n_chains, n_draws = selected[names[0]].shape
        flat_params = {name: value.reshape(-1) for name, value in selected.items()}
        log_prob = jax.jit(
            lambda params: jax.lax.map(
                lambda point: log_density(self.numpyro_model, (), {}, point)[0], params
            )
        )(flat_params)
        values = jnp.stack([selected[name] for name in names], axis=-1)
        values = np.asarray(jnp.swapaxes(values, 0, 1))
        log_prob = np.asarray(log_prob.reshape(n_chains, n_draws).T)
        if flat:
            return {"samples": values.reshape(-1, len(names)), "log_posterior": log_prob.reshape(-1)}
        return {"samples": values, "log_posterior": log_prob}

    def save_chain(self, save_fn, metadata=None):
        """Write a NUTS HDF5 chain; fail rather than overwrite an existing file."""
        chain = self.get_chain()

        def json_default(value):
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, np.generic):
                return value.item()
            raise TypeError(f"Cannot serialize {type(value).__name__} to JSON")

        info = {
            "names": list(self.free_priors),
            "labels": self.labels,
            "fixed_parameters": self.fixed_parameters,
            "ranges": self.ranges,
            "priors": {name: str(prior) for name, prior in self.priors.items()},
            "n_burnin": 0,
            "diagnostics": self.diagnostics,
            "metadata": {} if metadata is None else metadata,
        }
        serialized = json.dumps(info, default=json_default)
        with h5py.File(save_fn, "x") as f:
            f.attrs["chain_format"] = "cosmo_toolbox_nuts_v1"
            f.attrs["metadata"] = serialized
            f.create_dataset("samples", data=chain["samples"])
            f.create_dataset("log_posterior", data=chain["log_posterior"])
        self.logger.info("Saved NUTS chain to %s", save_fn)
