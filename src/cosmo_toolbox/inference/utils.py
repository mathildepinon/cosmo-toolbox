import numpy as np


def chi2(model, data, prec=None, cov=None, reduced=True, ndof=1):
    diff = model - data
    if prec is None:
        prec = np.linalg.inv(cov)
    chi2 = 0.5 * diff @ prec @ diff.T
    if reduced:
        chi2 /= ndof
    return chi2


def hartlap(ndata, nrealizations):
    """Hartlap correction for the inverse covariance matrix.

    Args:
        ndata (int): number of data points
        nrealizations (int): number of realizations used to estimate the covariance

    Returns:
        np.array: multiplicative correction to apply to the inverse covariance matrix
    """
    correction = (nrealizations - ndata - 2) / (nrealizations - 1)
    return correction


def hartlap_sum(cov1, cov2, ndata, n1, n2):
    """Hartlap-like correction to apply to the sum of two sample covariances, estimated from independent samples.
    See appendix F of https://arxiv.org/pdf/2411.12021 for the case where one of the covariance is exact. Here we assume both covariances are estimated from a finite number of independent samples.

    Args:
        ndata (int): number of data points
        nrealizations (int): number of realizations used to estimate the covariance

    Returns:
        np.array: matrix correction to apply to the inverse covariance matrix
    """
    cov_tot = cov1 + cov2
    prec_tot = np.linalg.inv(cov_tot)

    # eq. (F.11) in https://arxiv.org/pdf/2411.12021
    def get_D_matrix(cov, n): 
        print('cov shape', cov.shape)
        print('prec_tot shape', prec_tot.shape)
        tmp = np.matmul(prec_tot, cov)
        print('tmp shape', tmp.shape)
        trace = np.trace(tmp)
        print('trace shape', trace.shape)
        A = trace * np.eye(ndata)
        print('A shape', A.shape)
        B = A + tmp
        D = 1/(n-1) * np.matmul(tmp, B)
        return D
    
    D1 = get_D_matrix(cov1, n1)
    D2 = get_D_matrix(cov2, n2)
    D_tot = D1 + D2
    return np.eye(ndata) - D_tot


def plot_matrix(mat, s, ells=(0, 2, 4), norm=None, save_fn=None):
    ns = len(s)
    nells = len(ells)

    from matplotlib import pyplot as plt
    from matplotlib import colors

    plt.rcParams["figure.autolayout"] = False
    fig, lax = plt.subplots(nrows=nells, ncols=nells, sharex=False, sharey=False, figsize=(4.5, 4), squeeze=False)

    norm = colors.TwoSlopeNorm(vmin=-1, vcenter=0., vmax=1) if norm is None else norm
    #norm = None

    for i in range(nells):
        for j in range(nells):
            ax = lax[nells-1-i][j]
            mesh = ax.pcolor(s, s, mat[i*ns:(i+1)*ns,j*ns:(j+1)*ns].T, norm=norm, cmap=plt.get_cmap('RdBu'))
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