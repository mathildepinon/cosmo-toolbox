import numpy as np
import bacco
import baccoemu
emu = baccoemu.Matter_powerspectrum()


def get_omega_baryon(chain):
    return chain.get_param("omega_baryon_h2") / chain.get_param("hubble")**2

def get_omega_matter_h2(chain):
    return chain.get_param("omega_matter") * chain.get_param("hubble")**2

def get_omega_neutrino(chain):
    return chain.get_param("M_nu") / (93.14 * chain.get_param("hubble")**2)

def get_omega_cdm(chain):
    return chain.get_param("omega_matter") - chain.get_param("omega_baryon") - chain.get_param("omega_neutrino")

def get_sigma12(chain):
    # cosmo_pars = {name: chain.get_param(name) for name in ['omega_cdm', 'omega_baryon', 'sigma8', 'hubble', 'ns']}
    # cosmo_pars['neutrino_mass'] = chain.get_param("M_nu")
    # cosmo = bacco.Cosmology(**cosmo_pars)
    pars = {name: chain.get_param(name) for name in ['omega_matter', 'omega_baryon', 'sigma8', 'hubble', 'ns']}
    pars['neutrino_mass'] = chain.get_param("M_nu")
    pars['w0'] = np.full(len(pars['neutrino_mass']), -1)
    pars['wa'] = np.full(len(pars['neutrino_mass']), 0)
    pars['sigma8_cold'] = chain.get_param('sigma8')
    pars['A_s'] = emu.get_A_s(expfactor=1, **pars)
    return emu.get_sigma8(cold=True, expfactor=1, **pars)


def add_derived_params(chain):
    chain.add_derived(name='omega_baryon', func=get_omega_baryon, label=r'$\Omega_{\rm b}$')
    chain.add_derived(name='omega_matter_h2', func=get_omega_matter_h2, label=r'$\omega_{\rm m}$')
    chain.add_derived(name='omega_neutrino', func=get_omega_neutrino, label=r'$\Omega_{\nu}$')
    chain.add_derived(name='omega_cdm', func=get_omega_cdm, label=r'$\Omega_{\rm cdm}$')
    chain.add_derived(name='sigma12', func=get_sigma12, label=r'$\sigma_{12}$')
    return chain