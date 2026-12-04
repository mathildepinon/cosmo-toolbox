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


class CoupledBoundsModel:
    """Flat likelihood; emulator-like bound 0.04 <= wb/h^2 <= 0.06 and 0.6 <= h <= 0.8."""
    def hubble_interval(self, wb):
        return jnp.maximum(0.6, jnp.sqrt(wb / 0.06)), jnp.minimum(0.8, jnp.sqrt(wb / 0.04))

    def in_bounds(self, params):
        ob = params["omega_baryon_h2"] / params["hubble"] ** 2
        return (ob >= 0.04) & (ob <= 0.06) & (params["hubble"] >= 0.6) & (params["hubble"] <= 0.8)

    def __call__(self, params):
        return jnp.zeros(1)


class CoupledHubbleTest(unittest.TestCase):
    def test_conditional_hubble_matches_rejection_sampling(self):
        # a wide wb prior makes the coupled bound cut a large part of the (wb, h) plane
        wb_prior = dist.Normal(0.026, 0.004)
        sampler = NutsSampler(
            observation=jnp.zeros(1),
            precision_matrix=jnp.zeros((1, 1)),
            theory_model=CoupledBoundsModel(),
            priors={"omega_baryon_h2": wb_prior, "hubble": dist.Uniform(0.6, 0.8)},
        )
        self.assertIsNotNone(sampler._h_model)
        mcmc = sampler(num_warmup=500, num_samples=2000, num_chains=2, seed=1, progress_bar=False)
        self.assertLess(sampler.diagnostics["divergences"], 40)  # <1% (kinks of max/min in this toy)
        s = mcmc.get_samples()

        rng = np.random.default_rng(0)
        wb = rng.normal(0.026, 0.004, 4_000_000)
        h = rng.uniform(0.6, 0.8, wb.size)
        keep = (wb / h**2 >= 0.04) & (wb / h**2 <= 0.06)
        wb, h = wb[keep], h[keep]
        for ref, got in ((wb, s["omega_baryon_h2"]), (h, s["hubble"]), (wb / h**2, s["omega_baryon_h2"] / s["hubble"] ** 2)):
            self.assertAlmostEqual(float(got.mean()), ref.mean(), delta=0.05 * ref.std())
            self.assertAlmostEqual(float(got.std()), ref.std(), delta=0.05 * ref.std())
        self.assertTrue(bool(jnp.all(CoupledBoundsModel().in_bounds(s))))

        chain = sampler.get_chain(flat=True)
        self.assertEqual(chain["samples"].shape[1], 2)
        # physical log density = log N(wb) only (flat likelihood, constant uniform h)
        expected = wb_prior.log_prob(chain["samples"][:, 0]) + np.log(1.0)  # up to the constant in h
        self.assertTrue(np.allclose(chain["log_posterior"] - expected, (chain["log_posterior"] - expected)[0]))


if __name__ == "__main__":
    unittest.main()
