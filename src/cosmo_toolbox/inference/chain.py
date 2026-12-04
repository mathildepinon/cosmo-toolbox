import os
import time
from pathlib import Path
import logging
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import h5py, json
import emcee
import shutil
from getdist import plots, MCSamples


class Chain():
    """
    Class to read chains generated with sunbird's inference module.
    """
    def __init__(self, data=None, discard=None, thin=1, nwalkers=None, derived=None):
        self.logger = logging.getLogger(__name__)
        if discard is None:
            # Default to auto-discarding the burn-in recorded by the sampler
            # (if any), so users don't have to know/re-derive it themselves.
            # Still fully overridable by passing an explicit `discard`.
            discard = data.get('n_burnin', 0) if data is not None else 0
            if discard:
                self.logger.info(f'Auto-discarding {discard} recorded burn-in steps.')
        if data['samples'].ndim > 2:
            samples = data['samples']
            nsteps, nwalkers, ndim = data['samples'].shape
        else:
            if nwalkers is None:
                raise ValueError('If data is flattened, nwalkers should be specified.')
            nsteps = data['samples'].shape[0] // nwalkers
            ndim = len(data['names'])
            samples = data['samples'].reshape(nsteps, nwalkers, ndim)
        #print(samples.shape)
        samples = samples[discard:][::thin]
        self.samples =  samples.reshape(-1, ndim)
        self.nwalkers = nwalkers
        self.nsteps = samples.shape[0]
        self.ndim = ndim
        #print(self.samples.shape)
        #print('Number of unique samples', len(np.unique(self.samples[:, 0])))
        #print('Number of samples', len(self.samples[:, 0]))
        self.weights = None #data['weights']
        self.names = data['names']
        self.fixed_params = data['fixed_parameters']
        self.ranges = data['ranges']
        self.priors = data['priors']
        #self.loglike = data['log_likelihood']
        #self.max_likelihood = data['max_likelihood']
        self.log_posterior = data['log_posterior'][discard:][::thin]
        self.max_posterior = self.samples[self.log_posterior.argmax()]
        #self.markers = data['markers']
        self.labels = data['labels']
        self.diagnostics = data.get('diagnostics')
        self.metadata = data.get('metadata', {})
        self.bestfit = self.get_bestfit()
        self._derived = derived if derived is not None else {}

    @classmethod
    def load(self, filename, **kwargs):
        """
        Load a chain from a file.

        Args:
            filename (str): path to the chain file.

        Returns:
            dict: dictionary containing the chain.
        """
        filename = Path(filename)
        if filename.exists() and h5py.is_hdf5(filename):
            with h5py.File(filename, "r") as f:
                if f.attrs.get("chain_format") == "cosmo_toolbox_nuts_v1":
                    data = json.loads(f.attrs["metadata"])
                    data["samples"] = f["samples"][:]
                    data["log_posterior"] = f["log_posterior"][:]
                    return self(data, **kwargs)
        chain_files = sorted(
            chain_file
            for chain_file in filename.parent.glob(f"{filename.name}.chain_*")
            if not chain_file.name.endswith(".tmp")
        )
        if not chain_files and filename.exists():
            chain_files = [filename]
        if not chain_files:
            raise FileNotFoundError(f"No chain backend found for {filename}")

        samples_by_chain = []
        logp_by_chain = []
        data = None
        for chain_file in chain_files:
            temporary_file = Path(f"{chain_file}.tmp")
            shutil.copy2(chain_file, temporary_file)
            try:
                reader = emcee.backends.HDFBackend(temporary_file, read_only=True)
                samples_by_chain.append(reader.get_chain(flat=False))
                logp_by_chain.append(reader.get_log_prob(flat=False))
                with h5py.File(temporary_file, "r", swmr=True) as f:
                    meta = f["metadata"]
                    names = [n.decode() for n in meta.attrs["names"]]
                    labels_list = [l.decode() for l in meta.attrs["labels"]]
                    chain_data = {
                        "names": names,
                        "labels": dict(zip(names, labels_list)),
                        "fixed_parameters": json.loads(meta.attrs["fixed_parameters"]),
                        "ranges": json.loads(meta.attrs["ranges"]),
                        "priors": json.loads(meta.attrs["priors"]),
                        "n_burnin": int(meta.attrs.get("n_burnin", 0)),
                    }
            finally:
                temporary_file.unlink(missing_ok=True)
            if data is None:
                data = chain_data
            elif chain_data["names"] != data["names"]:
                raise ValueError("Chain backend files contain different parameters")
            elif chain_data["n_burnin"] != data["n_burnin"]:
                raise ValueError("Chain backend files have different recorded burn-in lengths")

        if any(samples.shape[0] != samples_by_chain[0].shape[0] for samples in samples_by_chain):
            min_steps = min(samples.shape[0] for samples in samples_by_chain)
            counts = [samples.shape[0] for samples in samples_by_chain]
            logging.getLogger(__name__).info(
                f"Chain backend files have different iteration counts {counts}; "
                f"truncating all to the minimum ({min_steps})."
            )
            samples_by_chain = [samples[:min_steps] for samples in samples_by_chain]
            logp_by_chain = [logp[:min_steps] for logp in logp_by_chain]
        data["samples"] = np.concatenate(samples_by_chain, axis=1)
        data["log_posterior"] = np.concatenate(logp_by_chain, axis=1)
        return Chain(data, **kwargs)

    def to_getdist(self, params=None, **kwargs):
        """
        Convert data to a GetDist MCSamples object.

        Args:
            data (dict): dictionary containing the chain data.

        Returns:
            MCSamples: GetDist MCSamples object.
        """
        settings={
            'smooth_scale_2D': 1.5,
            'fine_bins_2D': 400
        }
        if params is None:
            params = self.names

        arrays = []
        labels = []

        for p in params:
            arrays.append(self.get_param(p))
            labels.append(self.labels.get(p, p))

        samples = np.column_stack(arrays)
        mcsamples = MCSamples(
            samples=samples,
            #weights=chain.weights,
            names=params,
            ranges=self.ranges,
            labels=labels,
            #settings=settings,
            **kwargs,
        )
        # if add_derived:
        #     mcsamples = chain.add_derived_params(mcsamples)
        return mcsamples

    def get_param(self, name):
        # sampled parameters
        if name in self.names:
            return self.samples[:, self.names.index(name)]

        # fixed parameters
        elif name in self.fixed_params:
            return np.full(len(self.samples), self.fixed_params[name])

        # derived
        elif name in self._derived:
            return self._derived[name](self)

        else:
            raise ValueError(f'Parameter {name} not found in chain. If not sampled or fixed, you can add it as a derived parameter using `add_derived` method.')


    # def add_derived_params(self, mcsamples):
    #     """
    #     Add derived parameters to a MCSamples object.

    #     Args:
    #         mcsamples (MCSamples): GetDist MCSamples object.

    #     Returns:
    #         MCSamples: GetDist MCSamples object with derived parameters added.
    #     """
    #     if 'omega_matter' in self.names:
    #         omega_m_idx = self.names.index('omega_matter')
    #         hubble_idx = self.names.index('hubble')
    #         omega_m_h2 = self.samples[:, omega_m_idx] * self.samples[:, hubble_idx]**2
    #         mcsamples.addDerived(omega_m_h2, name='omega_matter_h2', label=r'$\omega_m$')
    #     if 'omega_baryon_h2' in self.names:
    #         omega_b_h2_idx = self.names.index('omega_baryon_h2')
    #         hubble_idx = self.names.index('hubble')
    #         omega_b = self.samples[:, omega_b_h2_idx] / self.samples[:, hubble_idx]**2
    #         mcsamples.addDerived(omega_b, name='omega_baryon', label=r'$\Omega_b$')
    #     return mcsamples

    def get(self, name):
        """
        Get parameter values by name.

        Parameters
        ----------
        name: str
            name of the parameter.

        Returns
        -------
        param_values: array
            array of shape ``self.samples.shape[0]``.
        """
        return self.get_param(name)

    def add_derived(self, name, label=None, range=None):
        """
        Add derived parameters.

        Parameters
        ----------
        name: str
            name of the derived parameter.
        fn: callable
            function to compute the derived parameter.
        label: str
            label for the derived parameter.
        """
        from cosmo_toolbox.cosmology import derived_parameters
        all_params = self.names + list(self.fixed_params.keys()) + list(self._derived.keys())
        func = lambda x: getattr(derived_parameters, name)(**{key: x.get(key) for key in all_params})
        if label is None:
            label = derived_parameters.labels[name]
        self._derived[name] = func
        self.labels[name] = label
        self.ranges[name] = range if range is not None else (None, None)

    def get_bestfit(self, dist='posterior', stat='mean', names=None):
        """
        Get the maximum a posterior point from a chain.

        Parameters
        ----------
        dist : str, default='posterior'
            Either 'posterior' or 'likelihood'.
        stat : str, default='mean'
            Statistics to return. Can be 'mean' or 'argmax' (maximum of ``dist``).

        Returns
        -------
        best_fit : array
            Array of shape ``self.samples.shape[1:]``.
        """
        if names is None:
            names = self.names
        samples = {name: self.get_param(name) for name in names}
        if stat=='argmax':
            #print('sample shape', self.samples.shape)
            #max_posterior = self.samples[self.log_posterior.argmax()]
            #print('max_posterior shape', max_posterior.shape)
            best_fit = {name: samples[name][self.log_posterior.argmax()] for name in names}
        elif stat=='mean':
            best_fit = {name: np.average(samples[name]) for name in names}
        best_fit.update(self.fixed_params)
        return best_fit

    def get_std(self, dist='posterior'):
        """
        Get the maximum a posterior point from a chain.

        Parameters
        ----------
        dist : str, default='posterior'
            Either 'posterior' or 'likelihood'.

        Returns
        -------
        std : array
            Array of shape ``self.samples.shape[1:]``.
        """
        std_vals = np.std(self.samples, axis=0, ddof=1)
        std_vals = {key: val for key, val in zip(self.names, std_vals)}
        std_vals.update(self.fixed_params)
        return std_vals

    def get_interval(self, param, nsigmas=1.):
        """
        Estimate n-sigma confidence interval(s).

        Parameters
        ----------
        param : str
            Name of the parameter for which to compute the confidence interval.

        nsigmas : int
            Return interval for this number of sigmas.

        Returns
        -------
        interval : tuple
            Tuple of lower and upper bounds (arrays of shape ``self.samples.shape[1:]``).
        """
        sample = self.samples[:, self.names.index(param)]
        if self.weights is None:
            weights = np.ones_like(sample)
        idx = np.argsort(sample)
        x = sample[idx]
        weights = weights[idx]
        nquantile = stats.norm.cdf(nsigmas, loc=0, scale=1) - stats.norm.cdf(-nsigmas, loc=0, scale=1)
        cdf = np.cumsum(weights)
        cdf /= cdf[-1]
        cdfpq = cdf + nquantile
        ixmaxup = np.searchsorted(cdf, cdfpq, side='left')
        mask = ixmaxup < len(x)
        if not mask.any():
            raise ValueError('Not enough samples ({:d}) for interval estimation'.format(x.size))
        indices = np.array([np.flatnonzero(mask), ixmaxup[mask]])
        xmin, xmax = x[indices]
        argmin = np.argmin(xmax - xmin)
        return (xmin[argmin], xmax[argmin])


    def plot_triangle(self, save_fn=None, add_bestfit=False, names=None, show=False, **kwargs):
        """Plot triangle plot
        """
        names = names if names is not None else self.names
        labels = [label.strip('$') for label in [self.labels[name] for name in names]]
        settings={
            'smooth_scale_2D': 1,
            'fine_bins_2D': 100
        }
        samples = self.to_getdist(params=names)
        #samples = MCSamples(samples=self.samples, names=names, labels=labels, ranges=self.ranges, settings=settings)
        g = plots.get_single_plotter(width_inch=6, scaling=False, ratio=1)
        g.settings.axis_marker_lw = 1.0
        g.settings.axis_marker_ls = "--"
        g.settings.title_limit_labels = False
        g.settings.axis_marker_color = "k"
        g.settings.legend_colored_text = True
        g.settings.figure_legend_frame = False
        g.settings.figure_legend_ncol = 1
        g.settings.linewidth_contour = 1.0
        g.settings.solid_colors = ['#2377e1', '#e03423', '#808080']
        g.settings.line_styles = g.settings.solid_colors
        g.triangle_plot(samples, **kwargs)
        plt.gcf().align_ylabels()
        bestfit = self.get_bestfit(names=names)
        if add_bestfit:
            params = kwargs['params'] if 'params' in kwargs else names
            finished = []
            ax_idx = 0
            for i, param1 in enumerate(params):
                for j, param2 in enumerate(params[::-1]):
                    if param2 in finished: continue
                    if param1 != param2:
                        g.fig.axes[ax_idx].plot(bestfit[param1], bestfit[param2],
                                                marker='*', ms=10.0, color='k', mew=1.0, mfc='w')
                    ax_idx += 1
                finished.append(param1)
        if save_fn:
            plt.savefig(save_fn, bbox_inches='tight')
        if show:
            plt.show()
        plt.close()

    def plot_trace(self, save_fn=None, show=False, nwalkers=500, names=None):
        """Parameter trace plot
        """
        names = self.names if names is None else names
        samples = self.samples.reshape(self.nsteps, self.nwalkers, self.ndim)
        if nwalkers is None:
            nwalkers = self.nwalkers
        nwalkers = min(nwalkers, self.nwalkers)
        subset = np.random.choice(self.nwalkers, size=nwalkers, replace=False)
        plot_samples = samples[:, subset, :]
        fig, ax = plt.subplots(len(names), 1, figsize=(6, 1*len(names)))
        ax = np.atleast_1d(ax)
        alpha = min(1.0, 10 / self.nwalkers)
        for i, name in enumerate(names):
            if name=='omega_baryon':
                omega_b_h2_idx = self.names.index('omega_baryon_h2')
                hubble_idx = self.names.index('hubble')
                ax[i].plot(plot_samples[:, :, omega_b_h2_idx]/plot_samples[:, :, hubble_idx]**2, alpha=alpha, c='C0')
                ax[i].set_ylabel(r'$\Omega_b$')
            else:
                ax[i].plot(plot_samples[:, :, self.names.index(name)], alpha=alpha, c='C0')
                ax[i].set_ylabel(self.labels.get(name, name))
            ax[i].set_xmargin(0)
        ax[i].set_xlabel('Iteration')
        plt.tight_layout()
        fig.align_ylabels()
        if save_fn:
            self.logger.info(f'Saving {save_fn}')
            plt.savefig(save_fn, bbox_inches='tight', dpi=300)
        if show:
            plt.show()
        plt.close()
