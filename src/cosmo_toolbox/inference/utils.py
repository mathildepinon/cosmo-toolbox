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
        tmp = np.matmul(prec_tot, cov)
        trace = np.trace(tmp)
        A = trace * np.eye(ndata)
        B = A + tmp
        D = 1/(n1-1) * np.matmul(tmp, B)
        return D
    
    D1 = get_D_matrix(cov1, n1)
    D2 = get_D_matrix(cov2, n2)
    D_tot = D1 + D2
    return np.eye(ndata) - D_tot