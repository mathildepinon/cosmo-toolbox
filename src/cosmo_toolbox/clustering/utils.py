import numpy as np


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