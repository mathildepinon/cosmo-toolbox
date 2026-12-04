import numpy as np

from bacco.mocks.utils_mock import fmock as mock


def mass_function(mass, bins, boxsize, return_x=True):
    vals, bins = np.histogram(mass, bins)
    bins_diff = np.diff(bins) # NB: need to provide bins in log space already if needed
    if return_x:
        bins_cen = (bins[1:]+bins[:-1])/2.
        return vals/boxsize**3/bins_diff, bins_cen
    else:
        return vals/boxsize**3/bins_diff
    

def create_shame(param, sim, num_mocks=4, old_beta=False, use_bias=True, GAB_nden_arr=[10**-4, 10**-2.25], SMF=None, fast=True, engine='python', seed=0):
    if isinstance(param, list):
        sigma_Mstell, _mergertime_factor, _fkP, _fkM, beta_lum  = param
    elif isinstance(param, dict):
        sigma_Mstell = param['sigma_logM']
        _mergertime_factor = param['log_tmerger']
        _fkP = param['fkP']
        _fkM = param['fkM']
        beta_lum = param['beta_lum']
        
    #### Transformation of fk, to avoid large values on high sigma_Mstell ####
    fkP = 2*_fkP * (0.075 + 1/(50*sigma_Mstell+2.353))
    fkM = 2*_fkM * (0.075 + 1/(50*sigma_Mstell+2.353))

    fk_sat = fkP-fkM
    fk_cen = fkP+fkM
    fs = 0
    mergertime_factor = 10**_mergertime_factor
    ##
    Mock_params = {}
    Mock_params['sigma_SHAMe']            = sigma_Mstell
    Mock_params["mergertime_factor"]      = mergertime_factor
    Mock_params["fk_cen"]                 = fk_cen if use_bias else None
    Mock_params["fk_sat"]                 = fk_sat if use_bias else None
    Mock_params["beta_lum"]               = beta_lum
    Mock_params["old_beta"]               = old_beta
    Mock_params["GAB_nden_arr"]           = GAB_nden_arr
    
    General_params = {}
    if num_mocks > 1:  
        General_params['num_mocks']           = num_mocks
        General_params['recicle_sham']        = {}
    General_params["LProp"]               = ['central','pos','halo_index','m200c','vel','infall_snap','vmax'] #,  , 'sdm_pos' # Lean Properties to load from the Simulation
    if use_bias: General_params["LProp"].append('bias')
    General_params['seed']                = seed
    General_params['fast_SHAM']           = fast
    General_params['SHAM_engine']         = engine
    General_params["Mass_Lum_Function"]   = SMF

    SHAMe = mock(Sim=sim, TypeOfMock='SHAMe', General_params=General_params, Mock_params=Mock_params)
    return SHAMe