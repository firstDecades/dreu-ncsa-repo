This folder will hold the various scripts for generating Kagome models using QuSpin.

The models will be stored in h5py format in a different folder (kagome_h5)

# Instructions for using ED and CPT Script
## definitions
Lx = length of x kagomes
Ly = length of y kagomes (generally Lx == Ly)
Lx_c = length of x kagomes per cluster
Ly_c = length of y kagomes per cluster
Mx = number of clusters along x
My = number of clusters along y
U = colomb interaction
t1 = nearest-neighbor hopping term
t2 = next-nearest-neigbhor hopping term, currently not used
mu = chemical potential term , not used
filling = electron filling
N_elec = 3*(Lx*Ly) * filling
N_up = int(N_elec // 2 + (N_elec % 2))
N_down = int(N_elec // 2)
N_elec_c = 3 * (Lx_c * Ly_c) * filling
N_up_c = int(N_elec_c // 2 + (N_elec_c % 2))
N_down_c = int(N_elec_c // 2)

## Exact Diagonalization Script

Key outputs: ed_2x2["n"] (charge density), ed_2x2["d"] (double occupancy), ed_2x2["C"] (spin), ed_2x2["C2"] (charge), ed_2x2["energy"] (total energy)

ed_2x2 = solve_exact_diagonalization(
    Lx= 2,
    Ly= 2,
    U= 2.0,
    filling= 1.0,   # Use 0.5 for quarter-filling (6 electrons), 1.0 for half-filling
    t= 0.3,              # = t1, no provision for t2 yet
)

## Cluster Perturbation Theory Script

# 3x3 target (27 sites) built from three 3x1 strips (9 sites each)
# Half-filling: N_up_c = 5, N_dn_c = 4 per strip -> 27 total electrons
cpt_3x3 = run_cpt_simulation(
    Lx_c=3,
    Ly_c=1,
    Mx=1,
    My=3,
    t1=1.0,
    t2=0.0,
    U=4.0,
    N_up_c=5,      # Omit (None) to auto-default to half-filling (5, 4)
    N_dn_c=4,
    tune_mu=True,
    n_quad=64,
    krylov_dim=120,
)

Returns
    -------
    dict[str, np.ndarray]
        Dictionary of target-lattice observables in flat_index(r, c, s, Lx_target) order:
        - 'n'        : (N_target,) local electron density <n_i>
        - 'd'        : (N_target,) local double occupancy <n_i,up n_i,dn>
        - 'rho_up'   : (N_target, N_target) spin-up single-particle density matrix
        - 'rho_dn'   : (N_target, N_target) spin-down single-particle density matrix
        - 'C_spin'   : (N_target, N_target) spin-spin correlation <S_i . S_j>
        - 'C_charge' : (N_target, N_target) density-density correlation <n_i n_j>
        - 'E_kin'    : float total kinetic energy
        - 'E_tot'    : float total ground-state energy E_kin + U * sum(d)
        - 'mu'       : float chemical potential used
        - 'dos'      : (len(omega_grid),) density of states (if omega_grid provided)