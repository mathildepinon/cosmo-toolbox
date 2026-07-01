import numpy as np


def chi2(model, data, prec=None, cov=None, reduced=True, ndof=1):
    diff = model - data
    if prec is None:
        prec = np.linalg.inv(cov)
    chi2 = 0.5 * diff @ prec @ diff.T
    if reduced:
        chi2 /= ndof
    return chi2