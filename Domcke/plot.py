# Global imports
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append("../")

# Local imports (adjust path if needed)
# Assuming spherical_harmonics utilities are available
# from fastPTA.angular_decomposition import spherical_harmonics as sph

plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern"],
        "axes.labelsize": 14,
        "font.size": 12,
        "legend.fontsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    }
)

# Configuration parameters matching run_many_with_saving.py
l_max = 3  # Maximum multipole order (matching script)
N_runs = 100  # Number of realizations per configuration
nside = 12  # HEALPix resolution
nfreqs = 15  # Number of frequency bins

# Pulsar counts from run_many_with_saving.py
Np_list = [70, 120] ##ADD MORE PULSARS IF NEEDED

def name(add_dipole, add_quadrupole, N_runs, npulsars, nside, nfreqs):
    """
    Construct file path matching run_many_with_saving.py naming convention.
    Base path: "generated_data/ff_"
    """
    base = "generated_data/ff_"
    
    # Encode simulation parameters
    to_append = f"{N_runs}_{npulsars}_{nside}_{nfreqs}"
    
    if add_dipole:
        to_append = "dipole_" + to_append
    elif add_quadrupole:
        to_append = "quadrupole_" + to_append
    
    return base + to_append + ".npz"


def load_clean(add_dipole, add_quadrupole, N_runs, npulsars, nside, nfreqs):
    """
    Load and clean spherical harmonic coefficient data from .npz file.
    Removes entries containing NaNs.
    Data structure from run_many_with_saving.py:
    - means: recovered c_lm coefficients (N_runs × n_params)
    - stds: uncertainties on c_lm (N_runs × n_params)
    - cdfs: cumulative distributions (N_runs × n_params)
    """
    data = np.load(
        name(add_dipole, add_quadrupole, N_runs, npulsars, nside, nfreqs),
        allow_pickle=True,
    )
    
    clms = data["means"]  # mean coefficients
    dclms = data["stds"]  # std deviations
    cdfs = data["cdfs"]  # cumulative distributions
    
    # Filter out rows with NaNs (matching your original code)
    cdfs = cdfs[~np.isnan(clms).any(axis=1)]
    dclms = dclms[~np.isnan(clms).any(axis=1)]
    clms = clms[~np.isnan(clms).any(axis=1)]
    cdfs = cdfs[~np.isnan(dclms).any(axis=1)]
    clms = clms[~np.isnan(dclms).any(axis=1)]
    dclms = dclms[~np.isnan(dclms).any(axis=1)]
    
    return clms, dclms, cdfs


# Map multipole order ℓ to indices of corresponding c_lm coefficients
# Matching the real spherical harmonic indexing from run_many_with_saving.py
l_to_indices = {
    0: [0],                    # monopole
    1: [1, 2, 3],             # dipole (3 components)
    2: [4, 5, 6, 7, 8],       # quadrupole (5 components)
    3: [9, 10, 11, 12, 13, 14, 15],  # octupole (7 components)
}


def compute_Cl(c_lm_vec, l):
    """
    Compute multipole power C_l = (1 / (2ℓ+1)) Σ_m c_lm^2
    """
    indices = l_to_indices[l]
    return np.sum(np.array(c_lm_vec)[indices] ** 2) / (2 * l + 1)


def compute_sigma_Cl(c_lm_unc, c_lm_mean, l):
    """
    Propagate uncertainties from c_lm to C_l using linear error propagation:
    σ_{C_ℓ} = (1/(2ℓ+1)) √(Σ_m (2·c_lm·σ_lm)²)
    """
    indices = l_to_indices[l]
    sigma_sq = 0.0
    for i in indices:
        c = c_lm_mean[i]  # mean coefficient
        sigma = c_lm_unc[i]  # std deviation
        sigma_sq += (2 * c * sigma) ** 2
    return np.sqrt(sigma_sq) / (2 * l + 1)


# Plotting configuration
colors = ["tab:red", "tab:blue", "tab:green", "tab:orange"]
list_labels = [r"\ell = 0", r"\ell = 1", r"\ell = 2", r"\ell = 3"]

# Injection types: (dipole, quadrupole, title)
# Matching run_many_with_saving.py: add_dipole and add_quadrupole flags
configs = [
    (False, False, "Isotropic injection"),
    (True, False, "Dipolar injection"),
    (False, True, "Quadrupolar injection"),
]

# Custom x-axis limits for each ℓ
xlims_per_l = {
    0: (1.0, 30),
    1: (0, 11),
    2: (0, 11),
    3: (0, 11),
}



# Line styles
dash_styles = [(0, ()), (0, ()), (0, ()), (0, ())]

# Figure: 4 rows (ℓ = 0..3), 3 cols (configurations)
fig, axes = plt.subplots(4, 3, figsize=(16, 8), sharey=True)
plt.subplots_adjust(hspace=-1.2, wspace=0.05)

for col, (add_dipole, add_quadrupole, title) in enumerate(configs):
    for row, l in enumerate([0, 1, 2, 3]):
        ax = axes[row, col]
        
        # Loop over different pulsar counts
        for i, (Np, color) in enumerate(zip(Np_list, colors)):
            # Load data using naming convention from run_many_with_saving.py
            clms, dclms, cdfs = load_clean(
                add_dipole, add_quadrupole, N_runs, Np, nside, nfreqs
            )
            
            # Normalize power spectrum by uncertainty: Ĉ_ℓ / σ_{C_ℓ}
            Cl_norm = [
                compute_Cl(c, l) / compute_sigma_Cl(s, c, l)
                for c, s in zip(clms, dclms)
            ]
            data = np.array(Cl_norm)
            data_clipped = data[data <= 1e3]  # remove outliers
            
            
            
            # Histogram normalized to max = 1
            counts, bins = np.histogram(data_clipped, bins=10)
            counts = counts / counts.max()
            ax.stairs(
                counts,
                bins,
                label=f"$N_p={Np}$",
                color=color,
                linestyle=dash_styles[i % len(dash_styles)],
                linewidth=3,
            )
            
            # Axis limits per ℓ (with special cases)
            ax.set_xlim(*xlims_per_l[l])
            ax.set_ylim(0, 1.05)
            if row == 1 and col == 1:
                ax.set_xlim(1, 10)
            if row == 2 and col == 2:
                ax.set_xlim(1, 20)
        
        # Axis labels and titles
        ax.set_xlabel(r"$\hat{C}_\ell / \sigma_{C_\ell}$", fontsize=11)
        if col == 0:
            ax.set_ylabel("Normalised Counts", fontsize=11)
        if row == 0:
            ax.set_title(title, fontsize=20)
        if col == 2:
            ax.text(
                1.02,
                0.4,
                rf"${list_labels[row]}$",
                transform=ax.transAxes,
                fontsize=20,
                va="center",
            )
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)

# Shared legend across all panels
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=len(Np_list),
    fontsize=15,
    bbox_to_anchor=(0.5, -0.05),
)

plt.tight_layout()
plt.savefig("PlotOutput.pdf")