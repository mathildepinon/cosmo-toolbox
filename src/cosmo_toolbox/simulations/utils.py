import numpy as np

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