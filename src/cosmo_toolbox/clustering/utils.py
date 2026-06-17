import numpy as np


def generate_random_catalog(size=10000, boxsize=(1000,)*3, offset=None, seed=0, position_type='pos'):
    boxsize = np.asarray(boxsize)
    if offset is None:
        offset = np.zeros(3)
    else:
        offset = np.asarray(offset)
    rng = np.random.RandomState(seed=seed)
    positions = [o + rng.uniform(0., 1., size)*b for o, b in zip(offset, boxsize)]
    if position_type=='pos':
        return np.asarray(positions).T
    else:
        return np.asarray(positions)


def apply_rsd(pos, vel, cosmology, los='z', boxsize=None, align_los=True):
    """
    Apply redshift-space distortions to positions `pos` given velocities `vel` along line-of-sight `los` (one of 'x', 'y', 'z').
    If `align_los` is True, positions are rotated to align the los on the z axis, otherwise they are left unchanged.

    Parameters
    ----------
    pos : array_like
        Positions of objects in real space, shape (N, 3).
    vel : array_like
        Velocities of objects, shape (N, 3).
    a : float
        Scale factor of the universe.
    cosmology : bacco.Cosmology 
        Cosmology object containing the necessary cosmological parameters.
    los : str, optional
        Line-of-sight direction, one of 'x', 'y', 'z', by default 'z'.
    align_los : bool, optional
        Whether to rotate positions to align the los on the z axis, by default True.   
    """
    # Apply redshift-space distortions
    vlos = np.array([1. * (los == axis) for axis in 'xyz'])
    a = cosmology.expfactor
    efunc = 100 * cosmology.Ez_function(a)
    pos_rsd = pos + vel * vlos[None, :]/(a*efunc)

    # Apply periodic boundary conditions if boxsize is provided
    if boxsize is not None:
        if boxsize.ndim == 0:
            boxsize = np.array((boxsize,)*3)
        pos_rsd = np.mod(pos_rsd, boxsize)

    # Rotate positions to align the line-of-sight with the z-axis if align_los is True
    if align_los & (los != 'z'): # rotate positions to align los on z axis
        los_idx = 'xyz'.index(los)
        pos_rsd[:, [los_idx, 2]] = pos_rsd[:, [2, los_idx]]

    return pos_rsd


def which_subbox(pos, boxsize, subbox):
    if np.array(boxsize).ndim == 0:
        boxsize = np.array((boxsize,)*3)
    if np.array(subbox).ndim == 0:
        subbox = np.array((subbox,)*3)
    n = np.round(boxsize / subbox).astype(int)
    idx = (pos[:, 0]/subbox[0]).astype(int)  + (pos[:, 1]/subbox[1]).astype(int) * n[0] + (pos[:, 2]/subbox[2]).astype(int) * n[0]*n[1]
    return idx