import numpy as np
import bacco
from bacco import Cosmology
from bacco.utils import AP_params
try:
    from bacco.mocks.utils_mock import _AP_params # bacco2
except:
    from bacco.Mock.UtilsMock import _AP_params

# from cosmo_toolbox.simulations.utils import create_mask
# from cosmo_toolbox.clustering.utils import generate_random_catalog, apply_rsd
# from cosmo_toolbox.clustering.xi_utils import compute_avg_xi
# #from pycorr import TwoPointCorrelationFunction, setup_logging


def get_cov(xi_sub, ells=(0, 2, 4), return_sep=False, return_mean=False):
    nells = len(ells)
    s = xi_sub['r']
    xiell = np.array([xi_sub[f'xi_l{ell:0d}'] for ell in ells])
    nsubboxes = xiell.shape[1]
    xiell = xiell.transpose(1, 0, 2)
    xiell_mean = np.mean(xiell, axis=0)
    xiell = xiell.reshape(nsubboxes, nells*len(s))
    xiell_cov = np.cov(xiell, rowvar=False)
    toret = []
    if return_sep:
        toret.append(s)
    toret.append(xiell_cov)
    if return_mean:
        mean_dict = dict(r=s, **{f'xi_l{ell:0d}': xiell_mean[ill] for ill, ell in enumerate(ells)})
        toret.append(mean_dict)
    if len(toret) > 1:
        return toret 
    else:
        return toret[0]
    
    
def cov_from_jackknife(realizations):
    njack, nbin = realizations.shape
    cov = np.zeros((nbin, nbin))
    mean = np.mean(realizations, axis=0)
    for i in range(nbin):
        for j in range(nbin):
            cov[i][j] = np.sum((realizations[:, i] - mean[i]) * (realizations[:, j] - mean[j]))
    cov *= (njack - 1.) / njack
    return cov


def cov_to_corrcoef(cov):
    """
    Return correlation matrix corresponding to input covariance matrix ``cov``.
    If ``cov`` is scalar, return 1.
    """
    if np.ndim(cov) == 0:
        return 1.
    stddev = np.sqrt(np.diag(cov).real)
    c = cov/stddev[:,None]/stddev[None,:]
    return c


def compute_SVD_prec(cov, nkeep):
    # eigen-decomposition
    eigvals, eigvecs = np.linalg.eigh(cov)

    # sort descending
    idx = eigvals.argsort()[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]

    # keep n modes
    U = eigvecs[:, :nkeep]
    Linv = np.diag(1.0 / eigvals[:nkeep])

    # truncated inverse covariance
    prec_svd = U @ Linv @ U.T

    return prec_svd


def plot_xi_corrcoef(cov, s, ells=(0, 2, 4), norm=None, save_fn=None):
    stddev = np.sqrt(np.diag(cov).real)
    corrcoef = cov / stddev[:, None] / stddev[None, :]

    ns = len(s)
    nells = len(ells)

    from matplotlib import pyplot as plt
    from matplotlib import colors

    plt.rcParams["figure.autolayout"] = False
    fig, lax = plt.subplots(nrows=nells, ncols=nells, sharex=False, sharey=False, figsize=(4.5, 4), squeeze=False)

    norm = colors.TwoSlopeNorm(vmin=-1, vcenter=0., vmax=1) if norm is None else norm

    for i in range(nells):
        for j in range(nells):
            ax = lax[nells-1-i][j]
            mesh = ax.pcolor(s, s, corrcoef[i*ns:(i+1)*ns,j*ns:(j+1)*ns].T, norm=norm, cmap=plt.get_cmap('RdBu'))
            ax.set_xscale('log')
            ax.set_yscale('log')
            if i>0: ax.xaxis.set_visible(False)
            else: ax.set_xlabel(r'$s$  [$h^{-1}$Mpc]')
            if j>0: ax.yaxis.set_visible(False)
            else: ax.set_ylabel(r'$s$  [$h^{-1}$Mpc]')
            text = r'{} $\times$ {}'.format(r'$\ell={}$'.format(ells[j % nells]), r'$\ell={}$'.format(ells[i]))
            props = dict(facecolor='white', alpha=0.5, edgecolor='white', boxstyle="Round, pad=0.2")
            ax.text(0.5, 0.95, text, horizontalalignment='center', verticalalignment='top', transform=ax.transAxes, color='black', fontsize=10, bbox=props)
            ax.grid(False)
            ax.set_aspect('equal')
        
    fig.subplots_adjust(left=0.15, right=0.85, bottom=0.15)
    cbar_ax = fig.add_axes([0.875, 0.15, 0.02, 0.8])
    cbar = fig.colorbar(mesh, cax=cbar_ax, norm=norm)
    plt.subplots_adjust(wspace=0.1, hspace=0.1)

    if save_fn is not None:
        plt.savefig(save_fn, dpi=300)
    return lax


def plot_xi_ds_corrcoef(cov, s, r, ells=(0, 2, 4), norm=None, save_fn=None):
    "Correlation coefficient of concatenated xi multipoles and dsigma."
    stddev = np.sqrt(np.diag(cov).real)
    corrcoef = cov / stddev[:, None] / stddev[None, :]

    ns = len(s)
    nr = len(r)
    nells = len(ells)

    from matplotlib import pyplot as plt
    from matplotlib import colors

    plt.rcParams["figure.autolayout"] = False
    fig, lax = plt.subplots(nrows=nells+1, ncols=nells+1, sharex=False, sharey=False, figsize=(5.5, 5), squeeze=False)

    norm = colors.TwoSlopeNorm(vmin=-1, vcenter=0., vmax=1) if norm is None else norm

    for i in range(nells+1):
        for j in range(nells+1):
            print(i, j)
            ax = lax[nells-i][j]
            s1 = np.copy(s)
            s2 = np.copy(s)
            ns1 = np.copy(ns)
            ns2 = np.copy(ns)
            if (i<nells) & (j<nells):
                text = r'{} $\times$ {}'.format(r'$\ell={}$'.format(ells[j % nells]), r'$\ell={}$'.format(ells[i]))
            if i==nells:
                s1 = r
                ns1 = nr
                if j!=nells:
                    text = r'{} $\times$ {}'.format(r'$\ell={}$'.format(ells[j % (nells+1)]), r'$\Delta \Sigma$')
            if j==nells:
                s2 = r
                ns2 = nr
                if i!=nells:
                    text = r'{} $\times$ {}'.format(r'$\Delta \Sigma$', r'$\ell={}$'.format(ells[i]))
            if (i==nells) and (j==nells):
                text = r'{} $\times$ {}'.format(r'$\Delta \Sigma$', r'$\Delta \Sigma$')
            print(len(s1), len(s2))
            print(corrcoef[i*ns1:(i+1)*ns1,j*ns2:(j+1)*ns2].T.shape)
            mesh = ax.pcolor(s1, s2, corrcoef[i*ns1:(i+1)*ns1,j*ns2:(j+1)*ns2].T, norm=norm, cmap=plt.get_cmap('RdBu'))
            ax.set_xscale('log')
            ax.set_yscale('log')
            if i>0: ax.xaxis.set_visible(False)
            else: 
                if j==nells:
                    ax.set_xlabel(r'$r_{\rm p}$  [$h^{-1}$Mpc]')
                else:
                    ax.set_xlabel(r'$s$  [$h^{-1}$Mpc]')
            if j>0: ax.yaxis.set_visible(False)
            else: 
                if i==nells:
                    ax.set_ylabel(r'$r_{\rm p}$  [$h^{-1}$Mpc]')
                else:
                    ax.set_ylabel(r'$s$  [$h^{-1}$Mpc]')
            props = dict(facecolor='white', alpha=0.5, edgecolor='white', boxstyle="Round, pad=0.2")
            ax.text(0.5, 0.95, text, horizontalalignment='center', verticalalignment='top', transform=ax.transAxes, color='black', fontsize=10, bbox=props)
            ax.grid(False)
            srange = np.log(np.max(s)/np.min(s))
            rrange = np.log(np.max(r)/np.min(r))
            axratio = srange/rrange
            # if (i<nells):
            #     if j<nells:
            #         ax.set_aspect('equal')
            #     if j==nells:
            #         ax.set_aspect(axratio)
            # if (j<nells):
            #     if i<nells:
            #         ax.set_aspect('equal')
            #     if i==nells:
            #         ax.set_aspect(1/axratio)
            # if (i==nells) and (j==nells):
            #     ax.set_aspect('equal')
                
        
    fig.subplots_adjust(left=0.15, right=0.85, bottom=0.15)
    cbar_ax = fig.add_axes([0.875, 0.15, 0.02, 0.8])
    cbar = fig.colorbar(mesh, cax=cbar_ax, norm=norm)
    plt.subplots_adjust(wspace=0.1, hspace=0.1)

    if save_fn is not None:
        plt.savefig(save_fn, dpi=300)
    return lax
