import logging
import os
import yaml
import importlib
import numpy as np
import h5py, json
from typing import Dict, Optional


class BaseSampler:
    def __init__(self,
        observation,
        precision_matrix,
        theory_model,
        priors,
        ranges: Optional[Dict[str, tuple]] = {},
        labels: Dict[str, str] = {},
        fixed_parameters: Dict[str, float] = {},
        **kwargs,
    ):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.theory_model = theory_model
        if fixed_parameters is None:
            fixed_parameters = {}
        self.fixed_parameters = fixed_parameters
        self.observation = observation
        self.priors = priors
        self.ranges = ranges
        self.labels = labels
        self.precision_matrix = precision_matrix
        self.ndim = len(self.priors.keys()) - len(self.fixed_parameters.keys())
        self.logger.info(f'Free parameters: {[key for key in priors.keys() if key not in fixed_parameters.keys()]}')
        self.logger.info(f'Fixed parameters: {[key for key in priors.keys() if key in fixed_parameters.keys()]}')
        for key, val in kwargs.items():
            setattr(self, key, val)

    def save_chain(self, save_fn, metadata=None):
        """Save the chain to a file
        """
        data = self.get_chain(flat=False)
        data_flat = self.get_chain(flat=True)
        names = [param for param in self.priors.keys() if param not in self.fixed_parameters]
        dof = len(self.observation) - self.ndim
        #maxl = data['samples'][data['log_likelihood'].argmax()]
        maxp = data_flat['samples'][data_flat['log_posterior'].argmax()]
        cout = {**data,
            'ranges': self.ranges,
            'priors': self.priors,
            'names': names,
            'labels': self.labels,
            'fixed_parameters': self.fixed_parameters,
            'dof': dof,
        #    'max_likelihood': maxl,
            'max_posterior': maxp,
        }
        if metadata:
            for key, val in metadata.items():
                cout[key] = val
        if hasattr(self, 'evidence'):
            logz, logz_error = self.evidence()
            cout['logz'] = logz
            cout['log_zerror'] = logz_error
        self.logger.info(f'Saving {save_fn}')
        np.save(save_fn, cout)

    def _save_metadata(self, filename):
        with h5py.File(filename, "a") as f:
            meta = f.require_group("metadata")

            meta.attrs["names"] = np.array(
                [p for p in self.priors.keys() if p not in self.fixed_parameters],
                dtype="S"
            )
            meta.attrs["labels"] = np.array(
                [self.labels[p] for p in self.priors.keys() if p not in self.fixed_parameters],
                dtype="S"
            )

            meta.attrs["fixed_parameters"] = json.dumps(self.fixed_parameters)
            meta.attrs["priors"] = json.dumps({k: str(v) for k, v in self.priors.items()})
            meta.attrs["ranges"] = json.dumps(self.ranges)
            meta.attrs["ndim"] = self.ndim
            meta.attrs["nobs"] = len(self.observation)
            meta.attrs["dof"] = len(self.observation) - self.ndim


class BasePrior:
    """
    Base class for loading priors from a YAML configuration file.
    """
    def __init__(self, filename: Optional[str] = None, stats_module: str = 'scipy.stats', add_latex: bool = True):
        """        
        Parameters
        ----------
        filename : str, optional
            Path to the YAML configuration file containing the priors.
        stats_module : str, optional
            The statistics module to use for the priors. Defaults to 'scipy.stats'
        add_latex : bool, optional
            Whether to add LaTeX formatting to the labels. Defaults to True
        """
        if filename is None:
            filename = '/dipc/mpinon/png-priors/src/png_priors/inference/shame_priors.yaml'
        self.filename = filename 
        self.priors = self.load_prior(filename, stats_module=stats_module)
        self.ranges = self.load_ranges(filename)
        self.labels = self.load_labels(filename, add_latex=add_latex)
        self.types = self.load_types(filename)

    @staticmethod
    def load_prior(filename: str, stats_module: str = 'scipy.stats') -> dict:
        """
        Load priors from a YAML configuration file.

        Parameters
        ----------
        filename : str
            Path to the YAML configuration file containing the priors.
        stats_module : str, optional
            The statistics module to use for the priors. Defaults to 'scipy.stats'

        Returns
        -------
        dict
            A dictionary where keys are parameter names and values are prior distributions.
        """
        with open(filename) as f:
            config = yaml.safe_load(f)
        priors = {}
        for param_name, param_config in config.items():
            prior = param_config['prior']
            if prior['distribution'] == 'uniform':
                if stats_module == 'scipy.stats':
                    min_uniform = prior.pop('min')
                    max_uniform = prior.pop('max')
                    prior['loc'] = min_uniform
                    prior['scale'] = max_uniform - min_uniform
                elif stats_module == 'numpyro.distributions':
                    prior['low'] = prior.pop('min')
                    prior['high'] = prior.pop('max')
                    prior['distribution'] = 'Uniform'
            elif (prior['distribution'] == 'norm') and (stats_module == 'numpyro.distributions'):
                prior['distribution'] = 'Normal'
            dist = getattr(importlib.import_module(stats_module), prior.pop("distribution"))
            priors[param_name] = dist(**prior)
        return priors
    
    @staticmethod
    def load_ranges(filename: str) -> dict[str, list]:
        """
        Load parameter ranges from a YAML configuration file.
        This includes only 'uniform' prior distributions (min, max).
        
        Parameters
        ----------
        filename : str
            Path to the YAML configuration file containing the priors.

        Returns
        -------
        dict[str, list]
            A dictionary where keys are parameter names and values are parameter ranges.
        """
        with open(filename) as f:
            config = yaml.safe_load(f)
        ranges = {}
        for param_name, param_config in config.items():
            prior = param_config['prior']
            if prior['distribution'] == 'uniform':
                ranges[param_name] = [prior['min'], prior['max']]
            else:
                range = param_config['range']
                ranges[param_name] = [range['min'], range['max']]
        return ranges
    
    @staticmethod
    def load_labels(filename: str, add_latex: bool = True) -> dict[str, str]:
        """
        Load parameter labels from a YAML configuration file.

        Parameters
        ----------
        filename : str
            Path to the YAML configuration file containing the priors.
        add_latex : bool, optional
            Whether to add LaTeX formatting to the labels. Defaults to True

        Returns
        -------
        dict[str, str]
            A dictionary where keys are parameter names and values are parameter labels.
        """
        with open(filename) as f:
            config = yaml.safe_load(f)
        labels = {}
        for param_name, param_config in config.items():
            label = param_config['latex']
            if add_latex:
                label = r'$' + label + '$'
            labels[param_name] = label
        return labels
    
    @staticmethod
    def load_types(filename: str) -> dict[str, str]:
        """
        Load parameter types (whether cosmological, SHAMe, BCM or sample parameters) from a YAML configuration file.

        Parameters
        ----------
        filename : str
            Path to the YAML configuration file containing the priors.

        Returns
        -------
        dict[str, str]
            A dictionary where keys are parameter names and values are parameter types.
        """
        with open(filename) as f:
            config = yaml.safe_load(f)
        types = {}
        for param_name, param_config in config.items():
            if 'type' in param_config.keys():
                type = param_config['type']
                types[param_name] = type
            else:
                types[param_name] = None
        return types
    
def get_priors(filename: Optional[str] = None, stats_module: str = 'scipy.stats'):
    """
    Return a dictionary of prior distributions, hard limits (ranges), and labels.
    """
    base_prior = BasePrior(filename=filename, stats_module=stats_module)
    return base_prior.priors, base_prior.ranges, base_prior.labels, base_prior.types