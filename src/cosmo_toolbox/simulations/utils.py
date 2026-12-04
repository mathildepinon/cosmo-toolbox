import os
import time
import numpy as np
import h5py

def get_group(snaplist_fn, z=0):
    """
    Get group number of a given redshift `z` from a snaplist file.
    """
    snaplist = np.loadtxt(snaplist_fn)
    a = 1/(1+z)
    idx = np.argmin(np.abs(snaplist[..., 1]-a))
    if len(snaplist.shape) > 1:
        return int(snaplist[idx, 0])
    else:
        return int(snaplist[idx])
    

def create_mask(sim, prop, cut=None, n=None, return_cut=False):
    mask_alive = np.repeat(True, len(prop))
    if cut is None:
        N = int(n * sim.header['BoxSize']**3)
        if len(prop[mask_alive]) <= N:
            cut = prop
        else:
            cut = np.sort(np.copy(prop[mask_alive]))[::-1][N]
    mask = (prop >= cut) & mask_alive
    if return_cut:
        return mask, cut
    return mask