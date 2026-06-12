import os
import logging
import numpy as np

import bacco

from cosmo_toolbox.utils.utils import BaseClass, mkdir


class Mock(BaseClass):
    """
    Class Mock, to store a few properties of a Simulation object to avoid load or storing the whole simulation. 
    """
    def __init__(self, sim, keep=dict(fof=['halo_mfof', 'halo_m200c'])):
        self.logger = logging.getLogger('Mock')
        self.logger.info('Initializing Mock')
        self.header = sim.header
        self.Cosmology = sim.Cosmology
        for key in keep.keys():
            if hasattr(sim, key):
                attr = sim.__getattribute__(key)
                if keep[key] is None:
                    newattr = attr
                else:
                    newattr = {prop: attr[prop] for prop in keep[key]}
                setattr(self, key, newattr)
            else:
                self.logger.warning('Simulation does not have attribute {}. Skipping.'.format(key))

    def __getstate__(self):
        state = {}
        state["__version__"] = 1
        for name in ['header', 'Cosmology', 'dm', 'sdm', 'fof', 'sub', 'galaxies']:
            if hasattr(self, name):
                state[name] = getattr(self, name)
        return state
    
    @classmethod
    def from_state(cls, state):
        new = cls.__new__(cls)

        new.logger = logging.getLogger("Mock")

        version = state.get("__version__", 0)
        if version != 1:
            raise ValueError(f"Unsupported version {version}")

        for name in ['header', 'Cosmology', 'dm', 'sdm', 'fof', 'sub', 'galaxies']:
            if name in state.keys():
                setattr(new, name, state[name])

        return new

    def save(self, filename):
        mkdir(os.path.dirname(filename))
        print(self.__getstate__())
        np.save(filename, self.__getstate__())
        self.logger.info('Saved {}.'.format(filename))

    @classmethod
    def load(cls, filename):
        print('Loading {}.'.format(filename))
        state = np.load(filename, allow_pickle=True).item()
        new = cls.from_state(state)
        return new
        

class ScaledMock(BaseClass):
    """
    Class ScaledMock, to store a few properties of a ScaledSimulation object. 
    """
    def __init__(self, ssim, cosmology=None, **kwargs):
        self.logger = logging.getLogger('ScaledMock')
        self.logger.info('Initializing ScaledMock')
        if hasattr(ssim, 'Cosmology'):
            self.Cosmology = ssim.Cosmology
        else:
            self.Cosmology = cosmology
        if isinstance(ssim, bacco.ScaledSimulation):
            self.ssim = [Mock(ssim.ssim[i], **kwargs) for i in range(2)]
        elif isinstance(ssim, bacco.ScaledMock):
            self.ssim = [Mock(ssim.smock[i], **kwargs) for i in range(2)]
        else:
            raise ValueError('ssim should be either a bacco.ScaledSimulation or a bacco.ScaledMock object.')

    def __getstate__(self):
        state = {}
        state["__version__"] = 1
        for name in ['header', 'Cosmology', 'ssim']:
            if hasattr(self, name):
                state[name] = getattr(self, name)
        return state

    @classmethod
    def from_state(cls, state):
        new = cls.__new__(cls)

        new.logger = logging.getLogger("ScaledMock")

        version = state.get("__version__", 0)
        if version != 1:
            raise ValueError(f"Unsupported version {version}")

        for name in ['header', 'Cosmology', 'ssim']:
            if name in state.keys():
                setattr(new, name, state[name])

        return new

    def save(self, filename):
        self.logger.info('Saving {}.'.format(filename))
        mkdir(os.path.dirname(filename))
        np.save(filename, self.__getstate__())

    @classmethod
    def load(cls, filename):
        print('Loading {}.'.format(filename))
        state = np.load(filename, allow_pickle=True).item()
        new = cls.from_state(state)
        return new