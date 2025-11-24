
"""
Complete Consolidated Script - Runs All Three Scenarios
1. Isotropic (monopole only)
2. With dipole 
3. With quadrupole (isotropic + quadrupole)
Saves data for each scenario separately
"""

# =============================================================================
# GLOBAL IMPORTS
# =============================================================================
import sys
import os
import jax
import jax.numpy as jnp
import numpy as np
import tqdm
from scipy.stats import norm
import healpy as hp
from scipy.integrate import simpson
from scipy.special import legendre
import scipy
import yaml

# =============================================================================
# JAX CONFIGURATION
# =============================================================================
which_device = "cpu"
jax.config.update("jax_default_device", jax.devices(which_device)[0])
jax.config.update("jax_enable_x64", True)

# =============================================================================
# PHYSICAL CONSTANTS
# =============================================================================
Hubble_over_h = 3.24e-18
hour = 3600
day = 24 * hour
yr = 365.25 * day
f_yr = 1 / yr
light_speed = 299792458.0
parsec = 3.085677581491367e16
Mpc = 1e6 * parsec

def compare_versions(version1, version2):
    """Compare two version strings."""
    v1_parts = [int(x) for x in version1.split('.')]
    v2_parts = [int(x) for x in version2.split('.')]
    for i in range(max(len(v1_parts), len(v2_parts))):
        v1 = v1_parts[i] if i < len(v1_parts) else 0
        v2 = v2_parts[i] if i < len(v2_parts) else 0
        if v1 > v2:
            return True
        elif v1 < v2:
            return False
    return True

@jax.jit
def compute_inverse(matrix):
    """Compute the inverse of a matrix using JAX."""
    return jnp.linalg.inv(matrix)

# =============================================================================
# SPHERICAL HARMONICS MODULE
# =============================================================================

if compare_versions(scipy.__version__, "1.15.0"):
    from scipy.special import sph_harm_y
else:
    from scipy.special import sph_harm
    def sph_harm_y(ell, m, theta, phi):
        return sph_harm(m, ell, phi, theta)

def get_l_max_real(real_spherical_harmonics):
    """Get maximum ell value from real spherical harmonics coefficients."""
    return int(np.sqrt(len(real_spherical_harmonics)) - 1)

def get_l_max_complex(complex_spherical_harmonics):
    """Get maximum ell value from complex spherical harmonics coefficients."""
    return int(np.sqrt(1.0 + 8.0 * len(complex_spherical_harmonics)) / 2 - 1.5)

def get_n_coefficients_real(l_max):
    """Get number of real spherical harmonic coefficients."""
    return int((l_max + 1) ** 2)

def get_sort_indexes(l_max):
    """Get sorting indexes for spherical harmonics."""
    l_values = np.arange(l_max + 1)
    m_values = np.arange(l_max + 1)
    l_grid, m_grid = np.meshgrid(l_values, m_values, indexing="xy")
    l_flat = l_grid.flatten()
    m_flat = m_grid.flatten()
    l_grid = l_flat[np.abs(m_flat) <= l_flat]
    m_grid = m_flat[np.abs(m_flat) <= l_flat]
    mm = np.append(-np.flip(m_grid[m_grid > 0]), m_grid)
    ll = np.append(np.flip(l_grid[m_grid > 0]), l_grid)
    return l_grid, m_grid, ll, mm, np.lexsort((mm, ll))

def complex_to_real_conversion(spherical_harmonics):
    """Convert complex to real spherical harmonics."""
    l_max = get_l_max_complex(spherical_harmonics)
    _, m_grid, _, _, sort_indexes = get_sort_indexes(l_max)
    zero_m = spherical_harmonics[m_grid == 0.0].real
    sign = (-1.0) ** m_grid[m_grid > 0]
    positive_spherical = np.sqrt(2.0) * spherical_harmonics[m_grid > 0.0]
    positive_m = np.einsum("i,i...->i...", sign, positive_spherical.real)
    negative_m = np.einsum("i,i...->i...", sign, positive_spherical.imag)
    all_spherical_harmonics = np.concatenate(
        (np.flip(negative_m, axis=0), zero_m, positive_m), axis=0
    )
    return all_spherical_harmonics[sort_indexes]

def real_to_complex_conversion(real_spherical_harmonics):
    """Convert real to complex spherical harmonics."""
    l_max = get_l_max_real(real_spherical_harmonics)
    _, _, _, mm, sort_indexes = get_sort_indexes(l_max)
    ordered_real_spherical_harmonics = np.zeros_like(real_spherical_harmonics)
    ordered_real_spherical_harmonics[sort_indexes] = real_spherical_harmonics
    zero_m = ordered_real_spherical_harmonics[mm == 0]
    positive_m = ordered_real_spherical_harmonics[mm > 0]
    negative_m = ordered_real_spherical_harmonics[mm < 0]
    m_positive = mm[mm > 0]
    complex_positive_m = (positive_m + 1j * negative_m[::-1]) / (
        np.sqrt(2.0) * (-1.0) ** m_positive
    )
    complex_spherical_harmonics = np.concatenate(
        (zero_m, complex_positive_m), axis=0
    )
    return complex_spherical_harmonics

def get_map_from_real_clms(clms_real, Nside, l_max=None):
    """Get HEALPix map from real spherical harmonic coefficients."""
    l_max = get_l_max_real(clms_real) if l_max is None else l_max
    clms_complex = real_to_complex_conversion(clms_real)
    my_map = hp.alm2map(clms_complex, Nside, lmax=l_max)
    return my_map

# =============================================================================
# DATASTREAM MODULE
# =============================================================================

@jax.jit
def unit_vector(theta, phi):
    """Compute unit vector from spherical coordinates."""
    x_term = jnp.sin(theta) * jnp.cos(phi)
    y_term = jnp.sin(theta) * jnp.sin(phi)
    z_term = jnp.cos(theta)
    return jnp.array([x_term, y_term, z_term]).T

@jax.jit
def get_u(theta, phi):
    """Compute derivative of unit vector with respect to theta."""
    x_term = jnp.cos(theta) * jnp.cos(phi)
    y_term = jnp.cos(theta) * jnp.sin(phi)
    z_term = -jnp.sin(theta)
    return jnp.array([x_term, y_term, z_term]).T

@jax.jit
def get_v(theta, phi):
    """Compute derivative of unit vector with respect to phi."""
    x_term = -jnp.sin(phi)
    y_term = jnp.cos(phi)
    z_term = 0.0 * phi
    return jnp.array([x_term, y_term, z_term]).T

@jax.jit
def get_plus_cross(theta, phi):
    """Compute plus and cross GW polarization tensors."""
    u = get_u(theta, phi)
    v = get_v(theta, phi)
    plus = jnp.einsum("...i,...j->...ij", u, u) - jnp.einsum("...i,...j->...ij", v, v)
    cross = jnp.einsum("...i,...j->...ij", u, v) + jnp.einsum("...i,...j->...ij", v, u)
    return plus, cross

@jax.jit
def get_F_pc(p_vec, k_vec, e_p_k, e_c_k):
    """Compute pattern function for pulsars and sky directions."""
    pp = jnp.einsum("...i,...j->...ij", p_vec, p_vec)
    e_p_pp = jnp.einsum("pij,...ij->...p", e_p_k, pp)
    e_c_pp = jnp.einsum("pij,...ij->...p", e_c_k, pp)
    den = 2.0 * (1.0 + jnp.einsum("pi,...i->...p", k_vec, p_vec))
    return e_p_pp / den, e_c_pp / den

@jax.jit
def get_R_pc(f_vec, distances, p_vec, theta_k, phi_k):
    """Compute linear response function for pulsars."""
    k_vec = unit_vector(theta_k, phi_k)
    e_p_k, e_c_k = get_plus_cross(theta_k, phi_k)
    F_p, F_c = get_F_pc(p_vec, k_vec, e_p_k, e_c_k)
    one_plus = 1.0 + jnp.einsum("pi,...i->...p", k_vec, p_vec)
    exponential = 1 - jnp.exp(
        -2.0j * jnp.pi * jnp.einsum("f,...,...p->...pf", f_vec, distances / light_speed, one_plus)
    )
    R_p_f = jnp.einsum("...,...f,f->...f", F_p, exponential, 1.0 / (2j * jnp.pi * f_vec))
    R_c_f = jnp.einsum("...,...f,f->...f", F_c, exponential, 1.0 / (2j * jnp.pi * f_vec))
    return R_p_f, R_c_f

@jax.jit
def get_s_I(h_p, h_c, R_p, R_c):
    """Project GWB realization onto response functions."""
    sp = jnp.einsum("p...,Ip...->I...", h_p, R_p)
    sc = jnp.einsum("p...,Ip...->I...", h_c, R_c)
    return sp + sc

@jax.jit
def get_s_I_fi(Tspan, fi, ff, h_p, h_c, R_p, R_c):
    """Project GWB realization with modified frequency integration window."""
    # Basic sinc terms
    sinc_minus = jnp.sinc((fi[:, None] - ff[None, :]) * Tspan)  # Shape: (n_fi, n_ff)
    sinc_plus = jnp.sinc((fi[:, None] + ff[None, :]) * Tspan)   # Shape: (n_fi, n_ff)
    
    # Additional correction terms
    cos_term = jnp.cos(jnp.pi * fi[:, None] * Tspan)  # Shape: (n_fi, 1)
    sinc_f = jnp.sinc(ff[None, :] * Tspan)              # Shape: (1, n_ff)
    
    # Correction factor: ff * cos(π fi T) / fi * sinc(π ff T)
    # Fixed: removed extra dimension from fi[:, None, None] -> fi[:, None]
    correction = (ff[None, :] * cos_term / fi[:, None]) * sinc_f  # Shape: (n_fi, n_ff)
    
    # Modified window functions
    window_minus = sinc_minus + correction  # Shape: (n_fi, n_ff)
    window_plus = sinc_plus - correction    # Shape: (n_fi, n_ff)
    
    # Project GW onto response functions
    h_R_tot = get_s_I(h_p, h_c, R_p, R_c)  # Shape: (n_pulsars, n_ff) = (I, f)
    
    # Apply modified windows and integrate
    to_int1 = jnp.einsum("If,gf->Igf", h_R_tot, window_minus)
    to_int2 = jnp.einsum("If,gf->Igf", jnp.conj(h_R_tot), window_plus)
    s_I = jnp.sum((to_int1 - to_int2), axis=-1)
    
    return s_I


# =============================================================================
# DATA CORRELATIONS MODULE
# =============================================================================

@jax.jit
def get_D_IJ_fifj(Tspan, fi, ff, h_tilde, distances, p_vec, theta_k, phi_k):
    """Compute covariance matrix at frequencies (fi,fj) for all pulsar pairs."""
    R_p, R_c = get_R_pc(ff, distances, p_vec, theta_k, phi_k)
    s_I = get_s_I_fi(Tspan, fi, ff, h_tilde[0], h_tilde[1], R_p, R_c)
    D_IJ = jnp.einsum("If,Jg->fgIJ", s_I, jnp.conjugate(s_I))
    return 2.0 * jnp.real(D_IJ)

@jax.jit
def get_D_IJ_fifj_normalization(Tspan, fi, ff, H_p_ff):
    """Compute normalization factor for the covariance matrix with modified window."""
    # Basic sinc terms
    sinc_minus = jnp.sinc((fi[:, None] - ff[None, :]) * Tspan)  # Shape: (n_fi, n_ff)
    sinc_plus = jnp.sinc((fi[:, None] + ff[None, :]) * Tspan)   # Shape: (n_fi, n_ff)
    
    # Correction terms (same as in get_s_I_fi)
    cos_term = jnp.cos(jnp.pi * fi[:, None] * Tspan)  # Shape: (n_fi, 1)
    sinc_f = jnp.sinc(ff[None, :] * Tspan)              # Shape: (1, n_ff)
    
    # Fixed: removed extra dimension
    correction = (ff[None, :] * cos_term / fi[:, None]) * sinc_f  # Shape: (n_fi, n_ff)
    
    # Modified window functions
    window_minus = sinc_minus + correction  # Shape: (n_fi, n_ff)
    window_plus = sinc_plus - correction    # Shape: (n_fi, n_ff)
    
    # Spectrum computation
    H_fj = 4 * jnp.pi * jnp.mean(H_p_ff, axis=0)
    spectrum = H_fj / (2.0 * jnp.pi * ff) ** 2
    
    # Normalization with squared modified windows
    normalization = (
        2.0 * 2.0 / 3.0
        * jnp.sum(
            (
                window_minus[:, None] * window_minus[None, :]
                + window_plus[:, None] * window_plus[None, :]
            )
            * spectrum[None, None, :],
            axis=-1,
        )
    )
    return normalization

# =============================================================================
# SIGNAL COVARIANCE MODULE
# =============================================================================

@jax.jit
def get_covariance_diagonal(signal_lm, gamma_IJ_lm, ff, S_f):
    """Compute diagonal covariance in frequency domain."""
    frequency_part = 4.0 / 3.0 * S_f / (2.0 * jnp.pi * ff) ** 2
    IJ_part = jnp.einsum("p,pIJ->IJ", signal_lm, gamma_IJ_lm)
    return jnp.einsum("f,IJ->fIJ", frequency_part, IJ_part)

@jax.jit
def get_dcovariance_diagonal(signal_lm, gamma_IJ_lm, ff, S_f):
    """Compute derivative of diagonal covariance."""
    identity = jnp.eye(len(signal_lm))
    frequency_part = 4.0 / 3.0 * S_f / (2.0 * jnp.pi * ff) ** 2
    d_IJ_part = jnp.einsum("pq,qIJ->pIJ", identity, gamma_IJ_lm)
    return jnp.einsum("f,pIJ->pfIJ", frequency_part, d_IJ_part)

# =============================================================================
# GENERATE DATA MODULE
# =============================================================================

def generate_gaussian(mean, sigma, size=None):
    """Generate complex Gaussian data."""
    real = np.random.normal(loc=mean, scale=sigma, size=size)
    imaginary = np.random.normal(loc=mean, scale=sigma, size=size)
    return (real + 1j * imaginary) / np.sqrt(2)

def generate_distance(n_pulsars, loc=3.1356587021094077, scale=0.2579495260515389):
    """Generate pulsar distances in parsecs."""
    return 10 ** np.random.normal(loc=loc, scale=scale, size=n_pulsars)

def generate_pulsar_sky_and_kpixels(Np, Nside, log10_loc_pc=3.1356587021094077, 
                                     log10_scale_pc=0.2579495260515389):
    """Generate pulsar sky positions and k-pixels."""
    Npix = hp.nside2npix(Nside)
    theta_k, phi_k = hp.pix2ang(Nside, np.arange(Npix))
    theta = jnp.arccos(np.random.uniform(-1.0, 1.0, Np))
    phi = jnp.array(np.random.uniform(0.0, 2.0 * jnp.pi, Np))
    p_vec = jnp.array(hp.ang2vec(theta, phi))
    cos_IJ = jnp.dot(p_vec, p_vec.T)
    cos_IJ = jnp.clip(cos_IJ, -1.0, 1.0)
    distance = generate_distance(Np, loc=log10_loc_pc, scale=log10_scale_pc)
    return p_vec, cos_IJ, distance, theta_k, phi_k

def generate_hpc_polarization_pixel_frequency(H_p_ff):
    """Generate Gaussian data for GW signal in pixel and frequency space."""
    Npix = H_p_ff.shape[0]
    nfrequencies = H_p_ff.shape[1]
    dOmega = 4 * jnp.pi / Npix
    sigma = jnp.sqrt(H_p_ff * dOmega)
    h_tilde = generate_gaussian(0.0, sigma, size=(2, Npix, nfrequencies))
    return h_tilde

# =============================================================================
# GET TENSORS MODULE - GAMMA COMPUTATION
# =============================================================================

def get_correlations_lm_IJ(p_vec, l_max, Nside):
    """Get gamma_IJ_lm correlation tensor."""
    npix = hp.nside2npix(Nside)
    theta_k, phi_k = hp.pix2ang(Nside, jnp.arange(npix))
    theta_k = jnp.array(theta_k)
    phi_k = jnp.array(phi_k)

    hat_k = unit_vector(theta_k, phi_k)
    pIpJ = jnp.einsum("iv,jv->ij", p_vec, p_vec)
    pIdotk = jnp.einsum("iv,jv->ij", p_vec, hat_k)

    sum_term = 1 + pIdotk
    diff = 1 - pIdotk
    second_term = -diff[:, None, :] * diff[None, ...]
    pk_qk = pIdotk[:, None, :] * pIdotk[None, ...]
    numerator = 2 * (pIpJ[..., None] - pk_qk) ** 2
    denominator = sum_term[:, None, :] * sum_term[None, ...]

    first_term = jnp.where(denominator != 0.0, numerator / denominator, 0.0)
    first_term = jnp.where(
        ((denominator == 0.0) & (jnp.bool_(jnp.floor(pk_qk)))),
        -2.0 * second_term,
        first_term,
    )

    gamma_pq = 3.0 / 8.0 * (first_term + second_term)

    n_pulsars = len(p_vec)
    n_lm = (l_max + 1) ** 2

    Y_lm_k = np.zeros((n_lm, npix))
    idx = 0
    for ell in range(l_max + 1):
        for m in range(-ell, ell + 1):
            Y_complex = sph_harm_y(ell, m, theta_k, phi_k)
            if m == 0:
                Y_lm_k[idx] = Y_complex.real
            elif m > 0:
                Y_lm_k[idx] = np.sqrt(2) * Y_complex.real * (-1)**m
            else:
                Y_lm_k[idx] = np.sqrt(2) * Y_complex.imag * (-1)**m
            idx += 1

    dOmega = 4 * np.pi / npix
    gamma_lm = np.einsum("ijp,lp->lij", np.array(gamma_pq), Y_lm_k) * dOmega
    gamma_lm = gamma_lm * (1 + np.eye(n_pulsars))[None, ...]

    return jnp.array(gamma_lm)

# =============================================================================
# ITERATIVE ESTIMATION MODULE
# =============================================================================

@jax.jit
def get_update_estimate_diagonal(parameters, data, gamma_IJ_lm, frequencies, S_f):
    """Compute parameter updates using iterative estimation."""
    C = get_covariance_diagonal(parameters, gamma_IJ_lm, frequencies, S_f)
    dC = get_dcovariance_diagonal(parameters, gamma_IJ_lm, frequencies, S_f)
    C_inv = compute_inverse(C)
    C_inv_dC = jnp.einsum("fij,afjk->afik", C_inv, dC)
    F = jnp.einsum("afij,bfji->ab", C_inv_dC, C_inv_dC)
    delta = jnp.einsum("fij,fjk->fik", C_inv, data - C)
    d_term = jnp.einsum("afij,fji->a", C_inv_dC, delta)
    F_inv = compute_inverse(F)
    res = jnp.einsum("ab,b->a", F_inv, d_term).real
    return res, F_inv

def iterative_estimation(update_function, theta, D_IJ, gamma_IJ_lm, ff, S_f, i_max=100):
    """Perform iterative estimation of parameters."""
    i = 0
    delta_theta = 1000
    uncertainties = 1e-10

    while i < i_max and jnp.max(jnp.abs(delta_theta / uncertainties)) > 1e-2:
        delta_theta, F_inv = update_function(theta, D_IJ, gamma_IJ_lm, ff, S_f)
        uncertainties = jnp.sqrt(jnp.diag(F_inv))
        theta += delta_theta
        i += 1

    converged = True if i < i_max else False
    return theta, uncertainties, converged

# =============================================================================
# MAIN SCRIPT - RUNS ALL THREE SCENARIOS
# =============================================================================

path_to_file = os.path.dirname(os.path.abspath(__file__)) if __file__ else "."
for k in ["generated_data"]:
    if not os.path.exists(k):
        os.makedirs(k)

print("="*70)
print("COMPLETE SCRIPT - ALL THREE SCENARIOS")
print("="*70)
print(f"Working directory: {path_to_file}")
print()

# Simulation parameters
N_runs = 100
NN_pulsars = [70, 120]
Tspan_yrs = 16.0
Tspan = Tspan_yrs * yr
nfreqs = 15
df_step = 0.05
f_in = 0.5

# Frequency grids
fi = jnp.arange(1, nfreqs + 1) / Tspan
ff = jnp.arange(f_in, nfreqs + 1, step=df_step) / Tspan

# Spectral density
S_fi = (fi / f_yr) ** (-7.0 / 3.0)
S_ff = (ff / f_yr) ** (-7.0 / 3.0)

# Spherical harmonics parameters
Nside = 12
l_max = 3
n_params = get_n_coefficients_real(l_max)

# Normalized frequency and spectrum
f0 = fi**0
S_f0 = 3 / 4 * (2 * jnp.pi) ** 2 * S_fi**0

# Initial guess
full_guess = np.zeros(n_params)
full_guess[0] = np.sqrt(4 * np.pi)
full_guess *= 10

# Define scenarios to run
scenarios = [
    {"add_dipole": False, "add_quadropole": False, "name": "Isotropic"},
    {"add_dipole": True, "add_quadropole": False, "name": "With Dipole"},
    {"add_dipole": False, "add_quadropole": True, "name": "With Quadrupole"}
]

print(f"Will run {len(scenarios)} scenarios:")
for i, scenario in enumerate(scenarios):
    print(f"  {i+1}. {scenario['name']}")
print()

# Loop over all scenarios
for scenario in scenarios:
    add_dipole = scenario["add_dipole"]
    add_quadropole = scenario["add_quadropole"]
    scenario_name = scenario["name"]

    print("\n" + "="*70)
    print(f"SCENARIO: {scenario_name}")
    print("="*70)
    print(f"add_dipole = {add_dipole}, add_quadropole = {add_quadropole}")
    print()

    # Initialize CLs for this scenario
    clms_real = np.zeros(n_params)
    clms_real[0] = 1 / np.sqrt(4 * np.pi)

    if add_dipole:
        clms_real[2] = 1 / np.sqrt(4 * np.pi) / np.sqrt(3)

    if add_quadropole:
        clms_real[6] = 1 / np.sqrt(5 * np.pi)

    print(f"True coefficients:")
    print(f"  Monopole: {clms_real[0]:.6f}")
    print(f"  Dipole:   {clms_real[2]:.6f}")
    print(f"  Quad:     {clms_real[6]:.6f}")
    print()

    # Generate HEALPix map
    Pk = get_map_from_real_clms(clms_real, Nside, l_max=l_max)
    H_p_ff = Pk[:, None] * S_ff[None, :]

    # Frequency-frequency normalization
    C_ff = get_D_IJ_fifj_normalization(Tspan, fi, ff, H_p_ff)
    inv_ff = compute_inverse(C_ff)

    # Run for each pulsar configuration
    for npulsars in NN_pulsars:
        # Generate filename
        path = "generated_data/ff_"
        if add_dipole:
            path += "dipole_"
        if add_quadropole:
            path += "quadrupole_"

        outname = (
            path
            + str(N_runs)
            + "_"
            + str(npulsars)
            + "_"
            + str(Nside)
            + "_"
            + str(nfreqs)
            + ".npz"
        )

        print(f"  Running N={npulsars} pulsars...")
        print(f"  Output: {outname}")

        # Initialize arrays
        means = np.zeros((N_runs, n_params))
        stds = np.zeros((N_runs, n_params))
        cdfs = np.zeros((N_runs, n_params))

        # Generate pulsar catalog ONCE
        p_vec, cos_IJ, distances, theta_k, phi_k = generate_pulsar_sky_and_kpixels(
            npulsars, Nside
        )
        distances *= parsec

        # Get gamma_IJ_lm
        gamma_IJ_lm = get_correlations_lm_IJ(p_vec, l_max, Nside)

        # Run multiple realizations
        for nn in tqdm.tqdm(range(N_runs), desc=f"    N={npulsars}"):
            h_tilde = generate_hpc_polarization_pixel_frequency(H_p_ff)

            D_IJ = get_D_IJ_fifj(
                Tspan, fi, ff, jnp.array(h_tilde),
                jnp.array(distances), p_vec, theta_k, phi_k
            )

            rescale_D_IJ = jnp.diagonal(
                jnp.einsum("fg,glab->flab", inv_ff, D_IJ),
                axis1=0, axis2=1
            ).T

            try:
                theta, uncertainties, _ = iterative_estimation(
                    get_update_estimate_diagonal,
                    full_guess, rescale_D_IJ, gamma_IJ_lm, f0, S_f0, i_max=100
                )

                means[nn] = theta
                stds[nn] = uncertainties
                cdfs[nn] = norm.cdf((clms_real - theta) / stds[nn])

            except Exception as e:
                print(f"      WARNING: Run {nn} failed: {e}")
                means[nn] = np.nan
                stds[nn] = np.nan
                cdfs[nn] = np.nan

        # Save results
        np.savez(
            outname,
            means=means, stds=stds, cdfs=cdfs,
            p_vec=p_vec, cos_IJ=cos_IJ, clms_real=clms_real,
            Nside=Nside, l_max=l_max, nfreqs=nfreqs,
            Tspan_yrs=Tspan_yrs, npulsars=npulsars, N_runs=N_runs
        )

        # Print summary
        monopole_mean = np.nanmean(means[:, 0])
        monopole_std = np.nanstd(means[:, 0])

        print(f"    Monopole: {monopole_mean:.6f} ± {monopole_std:.6f} (true: {clms_real[0]:.6f})")

        if add_dipole:
            dipole_mean = np.nanmean(means[:, 2])
            dipole_std = np.nanstd(means[:, 2])
            print(f"    Dipole:   {dipole_mean:.6f} ± {dipole_std:.6f} (true: {clms_real[2]:.6f})")

        if add_quadropole:
            quad_mean = np.nanmean(means[:, 6])
            quad_std = np.nanstd(means[:, 6])
            print(f"    Quad:     {quad_mean:.6f} ± {quad_std:.6f} (true: {clms_real[6]:.6f})")

        print(f"    Saved: {outname}")

print("\n" + "="*70)
print("ALL SCENARIOS COMPLETE")
print("="*70)
print("\nGenerated files:")
print("  - ff_10_X_12_15.npz              (isotropic)")
print("  - ff_dipole_10_X_12_15.npz       (with dipole)")
print("  - ff_quadrupole_10_X_12_15.npz  (with quadrupole)")
print("\nwhere X ∈ {70, 120, 200, 500}")
print("\nScript completed successfully!")

