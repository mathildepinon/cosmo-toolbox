import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist

from cosmo_toolbox.inference.chain import Chain
from cosmo_toolbox.inference.nuts_sampler import NutsSampler


class LinearModel:
    def __call__(self, params):
        return jnp.array([params["x"]])


class TwoParameterModel:
    def __call__(self, params):
        return jnp.array([params["z"] + params["x"] + params["fixed"]])


class NutsSamplerTest(unittest.TestCase):
    def setUp(self):
        self.sampler = NutsSampler(
            observation=jnp.array([1.0]),
            precision_matrix=jnp.eye(1),
            theory_model=LinearModel(),
            priors={"x": dist.Normal(0.0, 1.0)},
        )

    def test_gaussian_posterior_and_diagnostics(self):
        mcmc = self.sampler(
            num_warmup=300,
            num_samples=500,
            num_chains=2,
            seed=42,
            progress_bar=False,
        )
        samples = mcmc.get_samples(group_by_chain=True)["x"]
        self.assertEqual(samples.shape, (2, 500))
        # A standard normal prior and a unit-variance observation of 1 give N(0.5, 0.5).
        self.assertAlmostEqual(float(samples.mean()), 0.5, delta=0.15)
        self.assertAlmostEqual(float(samples.var()), 0.5, delta=0.15)
        self.assertIn("x", self.sampler.diagnostics["summary"])
        self.assertEqual(
            self.sampler.diagnostics["divergences"],
            int(mcmc.get_extra_fields()["diverging"].sum()),
        )
        self.assertEqual(mcmc.get_extra_fields(group_by_chain=True)["potential_energy"].shape, (2, 500))

    def test_short_run_and_invalid_initialization(self):
        with self.assertRaisesRegex(ValueError, "Unsupported initialization"):
            self.sampler(init_method="other")
        self.sampler(num_warmup=10, num_samples=3, init_method="uniform", progress_bar=False)
        self.assertIsNone(self.sampler.diagnostics["summary"])

    def test_chain_conversion_and_hdf5_roundtrip(self):
        sampler = NutsSampler(
            observation=jnp.array([1.0]),
            precision_matrix=jnp.eye(1),
            theory_model=TwoParameterModel(),
            priors={"z": dist.Uniform(-2, 2), "fixed": dist.Normal(0, 1), "x": dist.Normal(0, 1)},
            fixed_parameters={"fixed": 0.25},
            labels={"z": "z", "x": "x"},
        )
        with self.assertRaisesRegex(RuntimeError, "Run the sampler"):
            sampler.get_chain()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "chain.nuts"
            mcmc = sampler(num_warmup=100, num_samples=40, num_chains=2,
                           progress_bar=False, save_fn=path)
            data = sampler.get_chain()
            self.assertEqual(data["samples"].shape, (40, 2, 2))
            samples = mcmc.get_samples(group_by_chain=True)
            np.testing.assert_allclose(data["samples"][:, :, 0], np.asarray(samples["z"]).T)
            np.testing.assert_allclose(data["samples"][:, :, 1], np.asarray(samples["x"]).T)
            z, x = data["samples"][..., 0], data["samples"][..., 1]
            expected = -np.log(4) - 0.5 * (x**2 + np.log(2 * np.pi))
            expected -= 0.5 * (1 - z - x - 0.25)**2
            np.testing.assert_allclose(data["log_posterior"], expected, rtol=1e-6, atol=1e-6)
            flat = sampler.get_chain(flat=True, discard=2, thin=3)
            np.testing.assert_allclose(flat["samples"], data["samples"][2::3].reshape(-1, 2))
            np.testing.assert_allclose(flat["log_posterior"], data["log_posterior"][2::3].reshape(-1))
            chain = Chain.load(path, discard=2, thin=3)
            self.assertEqual(chain.names, ["z", "x"])
            self.assertEqual(chain.fixed_params, {"fixed": 0.25})
            self.assertEqual(chain.nsteps, 13)
            self.assertEqual(chain.nwalkers, 2)
            np.testing.assert_allclose(chain.samples, flat["samples"])
            np.testing.assert_allclose(chain.get_bestfit(stat="argmax")["z"],
                                       flat["samples"][flat["log_posterior"].argmax(), 0])
            self.assertEqual(chain.diagnostics["divergences"], sampler.diagnostics["divergences"])
            chain.plot_trace(save_fn=Path(directory) / "trace.png", names=["z"])
            with self.assertRaises(FileExistsError):
                sampler.save_chain(path)

    def test_existing_emcee_hdf5_load(self):
        import emcee
        import json

        with TemporaryDirectory() as directory:
            path = Path(directory) / "emcee.h5"
            backend = emcee.backends.HDFBackend(path)
            backend.reset(4, 1)
            state = emcee.State(np.ones((4, 1)), log_prob=np.zeros(4),
                                random_state=np.random.RandomState(0).get_state())
            backend.grow(1, None)
            backend.save_step(state, np.ones(4))
            with h5py.File(path, "a") as f:
                meta = f.create_group("metadata")
                meta.attrs["names"] = np.array(["x"], dtype="S")
                meta.attrs["labels"] = np.array(["x"], dtype="S")
                for key in ("fixed_parameters", "ranges", "priors"):
                    meta.attrs[key] = json.dumps({})
            chain = Chain.load(path)
            self.assertEqual(chain.samples.shape, (4, 1))


if __name__ == "__main__":
    unittest.main()
