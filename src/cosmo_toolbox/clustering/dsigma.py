import numpy as np
import time

import bacco
from bacco import Cosmology
from bacco.utils import AP_params
try:
    from bacco.mocks.utils_mock import _AP_params # bacco2
except:
    from bacco.Mock.UtilsMock import _AP_params
from bacco.statistics import tpcf_multipole

from cosmo_toolbox.clustering.utils import generate_random_catalog, which_subbox, apply_rsd
from cosmo_toolbox.clustering.covariance import cov_from_jackknife
from cosmo_toolbox.simulations.utils import create_mask


def compute_dsigma_subboxes(sim, pos_matter=None, n=None, prop=None, nsubboxes=27, los='z', ap=False, ap_cosmo='DESI_1perCent_As', **kwargs):

    try: 
        bacco.configuration.update({'physics': {'growth_method': 'reps'}}) # bacco2, needed for AP cosmology with massive neutrinos
    except:
        load_config() # original bacco

    boxsize = sim.header["BoxSize"]

    n3 = np.round(nsubboxes**(1/3.)).astype(int)

    if hasattr(sim, 'sub'):
        galaxies = sim.sub
    elif hasattr(sim, 'galaxies'):
        galaxies = sim.galaxies
    else:
        raise ValueError('No galaxies or sub-halos found in simulation.')

    mask = create_mask(sim, prop=galaxies[prop], n=n, return_cut=False)
    pos = galaxies['pos'][mask]
    vel = galaxies['vel'][mask]

    print('ngal', len(pos))

    los_idx = {'x': 0, 'y': 1, 'z': 2}

    if los=='combined':
        los = list(los_idx.keys())
    elif los in list(los_idx.keys()):
        los = list(los)
    else:
        raise ValueError(f'Invalid los: {los}, should be one of `x`, `y`, `z`, `combined`.')
    
    print('los', los)
    
    res = list()
    pos_rsd = dict()
    box = dict()
    pos_matter_los = dict()
    
    for l in los:
        pos_rsd[l] = apply_rsd(pos, vel, sim.Cosmology, los=l, boxsize=boxsize) # NB: rotates positions so that los is along z-axis

        swap_idx = [int(los_idx[l]), int(los_idx['z'])]
        pos_matter_los[l] = np.copy(pos_matter)
        pos_matter_los[l][:, swap_idx] = pos_matter[:, swap_idx[::-1]]

        # AP effect
        if ap:
            module = __import__('bacco.cosmology.parameters', fromlist=[ap_cosmo])
            cosmo = Cosmology(**getattr(bacco.cosmology.parameters, ap_cosmo))
            cosmo.set_expfactor(sim.Cosmology.expfactor)
            ap_params = AP_params(cosmo_original=sim.Cosmology, cosmo_target=cosmo, h_units=True, ztarget=1.0/cosmo.expfactor-1, return_for_target=False)
            print('Applying AP distortion parameters:', ap_params)
            pos_rsd[l], box[l] = _AP_params(pos_rsd[l], ap_params, boxsize, zspace_axis=2)
        else:
            box[l] = boxsize

    for l in los:
        subbox = np.array(box[l])/n3
        print('subbox size', subbox)
        idx = which_subbox(pos_rsd[l], box[l], subbox)
        idx_matter = which_subbox(pos_matter_los[l], box[l], subbox)

        ds_sub = dict(r=None, ds=list(), N1=list(), N2=list(), N2_sub=list(), wp=list(), bar_sigma=list())

        for i in range(np.round(n3**3).astype(int)):
            t0 = time.time()
            print('Computing xi for subbox number {:d}'.format(i))
            mask = (idx==i)
            mask_matter = (idx_matter==i)
            pos_rsd_sub = pos_rsd[l][mask]
            ds = bacco.statistics.compute_delta_sigma(sim.Cosmology, box[l], pos_gal=pos_rsd_sub, pos_matter=pos_matter_los[l], **kwargs)
            ds_sub['ds'].append(ds['ds'])
            ds_sub['r'] = ds['rp']
            ds_sub['N1'].append(len(pos_rsd_sub))
            ds_sub['N2'].append(len(pos_matter_los[l]))
            ds_sub['N2_sub'].append(np.sum(mask_matter))
            ds_sub['wp'].append(ds['wp'])
            ds_sub['bar_sigma'].append(ds['bar_sigma'])
            print(f'dsimga for 1 subbox computed in {time.time() - t0:.3f} s.')

        for key in ['ds', 'N1', 'N2', 'N2_sub', 'wp', 'bar_sigma']:
            ds_sub[key] = np.array(ds_sub[key])
        res.append(ds_sub)

    if isinstance(res, list):
        if len(res) > 1:
            pass # to do
        else:
            res = res[0]

    return res