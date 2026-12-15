
# =============================================================================
# ED ORACLE

#Helper: Generate 2D real-space coordinates for Kagome clusters
from quspin.basis import spinful_fermion_basis_1d
from quspin.operators import hamiltonian
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import quspin as qp
import h5py
import gc

#CPT imports
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import scipy.linalg as la
import scipy.optimize as opt
from quspin.basis import spinful_fermion_basis_general

# =============================================================================
# 1. KAGOME GEOMETRY
# =============================================================================

A1 = np.array([1.0, 0.0])                    # Bravais vectors (triangular)
A2 = np.array([0.5, np.sqrt(3) / 2])
BASIS = {0: np.array([0.0, 0.0]),            # A
         1: A1 / 2,                          # B
         2: A2 / 2}                          # C

# The 12 directed bonds, as (d_row, d_col, sublattice_from, sublattice_to).
# Verified by distance search: these are ALL nearest-neighbour bonds, degree 4.
BOND_TABLE_T1 = [
    (-1,  0, 0, 2), (-1, +1, 1, 2),
    ( 0, -1, 0, 1), ( 0,  0, 0, 1), ( 0,  0, 0, 2),
    ( 0,  0, 1, 0), ( 0,  0, 1, 2), ( 0,  0, 2, 0), ( 0,  0, 2, 1),
    ( 0, +1, 1, 0), (+1, -1, 2, 1), (+1,  0, 2, 0),
]
# Next-nearest-neighbor (t2) directed offsets matching the same (A=0, B=1, C=2) basis
BOND_TABLE_T2 = [
    (-1,  0, 0, 1), (-1, +1, 0, 2), (-1, +1, 1, 0), (-1, +2, 1, 2),
    ( 0, -1, 0, 2), ( 0, -1, 1, 2), ( 0, +1, 2, 0), ( 0, +1, 2, 1),
    (+1, -2, 2, 1), (+1, -1, 0, 1), (+1, -1, 2, 0), (+1,  0, 1, 0),
]

def site_positions(Lx, Ly):
    """Cartesian position of every site. Returns array of shape (L, L, 3, 2)."""
    pos = np.zeros((Lx, Ly, 3, 2))
    for r in range(Lx):
        for c in range(Ly):
            for s in range(3):
                pos[r, c, s] = r * A2 + c * A1 + BASIS[s]
    return pos
    
def flat_index(r, c, s, Lx):
    """
    Map unit-cell coordinates (row, col, sublattice) to a 1D flat site index.
 
    Parameters
    ----------
    r : int
        Row index along y-axis in [0, Ly).
    c : int
        Column index along x-axis in [0, Lx).
    s : int
        Sublattice basis index in {0, 1, 2}.
    Lx : int
        Number of unit cells along the x-axis (row stride width).
 
    Returns
    -------
    int
        Flat site index in [0, 3 * Lx * Ly).
    """
    return (r * Lx + c) * 3 + s
    
def build_adjacency(
    Lx: int,
    Ly: int,
    bond_table: List[Tuple[int, int, int, int]] = BOND_TABLE_T1,
    bc_x: str = "periodic",
    bc_y: str = "periodic",
) -> Dict[int, List[int]]:
    """
    Build a directed adjacency list for an Lx x Ly Kagome lattice.
 
    Parameters
    ----------
    Lx, Ly : int
        Number of unit cells along x (columns) and y (rows).
    bond_table : list of tuple
        Directed bond offsets (dr, dc, s_from, s_to).
    bc_x, bc_y : {'periodic', 'open'}
        Boundary conditions along x and y axes.
 
    Returns
    -------
    dict[int, list[int]]
        Adjacency mapping site_i -> list of neighbor sites j.
    """
    num_sites = 3 * Lx * Ly
    adj: Dict[int, List[int]] = {i: [] for i in range(num_sites)}
 
    for r in range(Ly):
        for c in range(Lx):
            for (dr, dc, s_from, s_to) in bond_table:
                r_target = r + dr
                c_target = c + dc
 
                if bc_y == "periodic":
                    r_target %= Ly
                elif not (0 <= r_target < Ly):
                    continue
 
                if bc_x == "periodic":
                    c_target %= Lx
                elif not (0 <= c_target < Lx):
                    continue
 
                i = flat_index(r, c, s_from, Lx)
                j = flat_index(r_target, c_target, s_to, Lx)
                if j not in adj[i]:
                    adj[i].append(j)
 
    return adj
    
def pair_displacements(Lx, Ly, A1=np.array([1.0, 0.0]), A2=np.array([0.5, np.sqrt(3)/2])):
    """
    Minimum-image relative displacement r_ij for every ordered pair on an Lx x Ly Kagome lattice.
    Returns (best, best_norm) with shapes (N, N, 2) and (N, N), where N = 3 * Lx * Ly.
    Used as input to the pair decoder.
    """
    # Extract coordinates for all N = 3 * Lx * Ly sites
    pos = site_positions(Lx, Ly).reshape(-1, 2)          # (N, 2)
    N = pos.shape[0]
    
    # Lattice vectors of the Lx x Ly supercell
    T1 = Lx * A1
    T2 = Ly * A2
    
    best = np.full((N, N, 2), np.inf)
    best_norm = np.full((N, N), np.inf)
    
    # Search over 3x3 periodic image wrap-arounds
    for m in (-1, 0, 1):
        for n in (-1, 0, 1):
            shift = m * T1 + n * T2
            d = pos[None, :, :] - pos[:, None, :] + shift
            nrm = np.linalg.norm(d, axis=-1)
            
            take = nrm < best_norm
            best_norm[take] = nrm[take]
            best[take] = d[take]
            
    return best, best_norm
def get_kagome_positions(nx: int, ny: int) -> np.ndarray:
    """
    Generates (x, y) coordinates for an nx by ny Kagome lattice.
    Each unit cell contains 3 sites (base=0,1; tip=2).
    Total sites generated = nx * ny * 3.
    """
    positions = []
    
    for y in range(ny):
        for x in range(nx):
            # Kagome Bravais lattice shift vectors.
        
            cell_origin = y * A2 + x * A1   # matches site_positions: r*A2 + c*A1
            
            positions.append(cell_origin + BASIS[0])  # site 0 (A)
            positions.append(cell_origin + BASIS[1])  # site 1 (B)
            positions.append(cell_origin + BASIS[2])  # site 2 (C)
            
    return np.array(positions)

def get_kagome_bonds(Lx, Ly) -> list:
    """Helper function to find all bonds of a specific distance using Minimum Image Convention."""
    #Lx = L
    #Ly = L
    target_dist = [0.5, np.sqrt(3.0)/2.0]
    
    positions = get_kagome_positions(Lx, Ly)
    #num_sites = len(positions)
    num_sites = 3 * Lx * Ly
    
    #a1 = np.array([2.0, 0.0])
    #a2 = np.array([1.0, np.sqrt(3)])
    
    L1 = Lx * A1
    L2 = Ly * A2
    
    nx_range = [-1, 0, 1] if Lx > 1 else [0]
    ny_range = [-1, 0, 1] if Ly > 1 else [0]
    
    t1_bonds = []
    t2_bonds = []
    
    for i in range(num_sites):
        for j in range(i + 1, num_sites): 
            delta = positions[j] - positions[i]

            min_dist = float('inf')
            best_nx = 0
            best_ny = 0
            
            for nx in nx_range:
                for ny in ny_range:
                    shift = nx * L1 + ny * L2
                    dist = np.linalg.norm(delta + shift)
                    
                    if dist < min_dist:
                        min_dist = dist
                        best_nx = nx
                        best_ny = ny

            #CHANGE
            #t1_bonds.append((i, j))
            if np.isclose(min_dist , target_dist[0], atol=1e-4):
                t1_bonds.append((i, j))
            elif np.isclose(min_dist, target_dist[1], atol=1e-4):
                t2_bonds.append((i,j))
                
    return t1_bonds, t2_bonds
        
def build_fermi_hubbard_hamiltonian(Lx, Ly, U, filling, t, basis):
    """
    Builds a sparse SciPy matrix for the Fermi-Hubbard model on a Kagome sub-cluster.
    Restricts the Hilbert space to exactly N_up and N_down electrons.
    """
    
    # 1. Restrict the Hilbert Space
    # This single line drops the matrix size from 4^N down to (N C N_up) * (N C N_down)
    #Lx = L
    #Ly = L
    N_elec = 3*(Lx*Ly) * filling
    t1 = t
    t2 = 0.0
    #U = U
    theta_x = 0.0
    theta_y = 0.0
    bc_x = 'periodic'
    bc_y = 'periodic'
    
    #rij, dist = pair_displacements(L)
    #N = dist.shape[0] #num sites
    
    N_up = int(N_elec // 2 + (N_elec % 2))
    N_down = int(N_elec // 2)
    
    sites = 3 * Lx * Ly
    #basis = qp.basis.spinful_fermion_basis_1d(L=sites, Nf=(N_up, N_down))

    # 2. Get Lattice Bonds (You will need a helper function for your specific geometry)
    # These should be lists of tuples representing directional bonds: [(i, j), ...]
    # For Kagome, you only want to list each bond ONCE (e.g., i < j) because we use herm_con=True later.
    t1_bonds, t2_bonds = get_kagome_bonds(Lx, Ly)

    # 3. Format Interaction Lists for QuSpin
    # QuSpin uses operator strings where the left side of '|' is spin-up, right side is spin-down.
    
    # Hubbard U: n_{i,up} * n_{i,down}
    interaction_U = [[U, i, i] for i in range(sites)]

    # Hopping t: c^\dagger_i c_j 
    # '-' sign is included here because the physical hopping lowers the energy
    hop_up_t1 = [[-t1, i, j] for i, j in t1_bonds] + [[-t1, j, i] for i, j in t1_bonds]
    hop_dn_t1 = [[-t1, i, j] for i, j in t1_bonds] + [[-t1, j, i] for i, j in t1_bonds]
    
    hop_up_t2 = [[-t2, i, j] for i, j in t2_bonds] + [[-t2, j, i] for i, j in t2_bonds]
    hop_dn_t2 = [[-t2, i, j] for i, j in t2_bonds] + [[-t2, j, i] for i, j in t2_bonds]
    
    # Combine into QuSpin's static operator list
    static_operators = [
        ["n|n", interaction_U],     # U on both spins
        ["+-|", hop_up_t1],         # t1 hopping for spin-up
        ["|+-", hop_dn_t1],         # t1 hopping for spin-down
        ["+-|", hop_up_t2],         # t2 hopping for spin-up
        ["|+-", hop_dn_t2]          # t2 hopping for spin-down
    ]

    # 4. Build the Hamiltonian
    # FALSE herm_con=True automatically generates the Hermitian conjugates (the c^\dagger_j c_i terms), FALSE
    # meaning you don't have to manually write the reverse bonds.
    #print("Forming Hamiltonian")
    H = hamiltonian(
        static_operators, 
        dynamic_list=[], 
        basis=basis, 
        dtype=np.complex128, 
        check_herm=False,
        check_pcon=False, # Skips a slow internal symmetry check
        check_symm=False  
    )

    # 5. Extract and return as standard SciPy CSR sparse matrix
    return H.tocsr()

def solve_exact_diagonalization(Lx, Ly, U, filling, t):
    """
    Solves exact quantum properties for small Kagome sub-clusters using SciPy sparse ED.
    Expects Lx, Ly, U, electron filling, t
    """
    # Step A: Parse input JSON string from Agent
    #changed inputs to directly get sites, t2, and U
    

    #Lx = L
    #Ly = L
    N_elec = 3*(Lx*Ly) * filling
    t1 = t
    t2 = 0.0
    #U = U
    theta_x = 0.0
    theta_y = 0.0
    bc_x = 'periodic'
    bc_y = 'periodic'
    
    rij, dist = pair_displacements(Lx, Ly)
    N = dist.shape[0] #num sites
    
    N_up = int(N_elec // 2 + (N_elec % 2))
    N_down = int(N_elec // 2)
    
    sites = 3 * Lx * Ly

    #TABC
    avg_energy = 0.0
    energy_zero = 0.0
    psi_zero = None
    params_zero = None
    average_observables = None
    
    #twists = [(0.0,0.0), (0.0,np.pi), (np.pi, 0.0), (np.pi, np.pi)]
    twists = [(0.0, 0.0)]
    for theta_x, theta_y in twists:
        #params['theta_x'] = theta_x
        #params['theta_y'] = theta_y
        # Step B: Build your sparse Kagome Hamiltonian H
        # (Note: Replace this stub with your actual Hamiltonian builder)
        num_qubits = 2 * sites
        #H_sparse = sp.csr_matrix((2**num_qubits, 2**num_qubits), dtype=np.complex128)]
        min_energy = 0.0
        best_k = 0
        best_gs_vector = None
        best_basis = None
        for k in range(Lx):
            #print("Currently in: ", k)
            basis_k = qp.basis.spinful_fermion_basis_1d(
                L=sites, 
                Nf=(N_up, N_down),
                a=3,
                kblock=k
            )
            #print("Basis formed")
            H_sparse = build_fermi_hubbard_hamiltonian(Lx, Ly, U, filling, t, basis_k)
            E_k, psi_k = spla.eigsh(H_sparse, k=1, which = "SA")
            #print("Hamiltonian formed")
            if min_energy == 0.0:
                min_energy = E_k[0]
                best_gs_vector = psi_k[:,0].copy()
                best_basis = basis_k
                best_k = k
            if E_k[0] < min_energy:
                min_energy = E_k[0]
                best_gs_vector = psi_k[:,0].copy()
                best_basis = basis_k
                best_k = k
            del H_sparse, E_k, psi_k
            gc.collect()
            #print('pass, ', k)
        #basis = qp.basis.spinful_fermion_basis_1d(L=sites, Nf=(N_up, N_down))
    
        # Step C: Diagonalize to find Ground State (k=1 smallest algebraic eigenvalue)
        #k_request = min(4, H_sparse.shape[0] - 2)
        #ground_eigenvalue, ground_eigenvector = spla.eigsh(
        #    H_sparse, k=1, which="SA"
            #H_sparse, k=3, which="SA"
            #H_sparse, k = k_request, which = 'SA'
        #)
        ground_eigenvalue = min_energy
        ground_eigenvector = best_gs_vector
        # Flatten state vector for 1D array operations
        ground_state = ground_eigenvector
        e_ground = float(np.real(ground_eigenvalue))
        #tolerance = 1e-8
        #degenerate_indices = np.where(np.abs(ground_eigenvalue - e_ground) < tolerance)[0]
        #degeneracy_count = len(degenerate_indices)
    
        # Step D: Get site geometry coordinates
        site_positions = get_kagome_positions(Lx, Ly)
    
        # Step E: Compute Observables via the helper function, NOTE: for all degeneracy states
        observables_n = compute_kagome_observables(
            ground_state = ground_state,
            num_sites = sites,
            Lx = Lx,
            Ly = Ly,
            site_positions = site_positions,
            basis = best_basis
        )

        if (theta_x, theta_y) == (0.0, 0.0):
            energy_zero = e_ground
            params_zero = {"Lx": Lx, "Ly":Ly, "U": U, "t1": t1, "t2": t2}
            psi_zero = ground_state.copy()
            observables_zero = observables_n.copy()

        if average_observables is None:
            average_observables = {k: np.array(v)/float(len(twists)) for k, v in observables_n.items()}
        else:
            for k in average_observables:
                average_observables[k] += np.array(observables_n[k]) /float(len(twists))

                
        avg_energy += e_ground/float(len(twists))
        
    # Step F: Assemble and Return Full Results Dict as JSON String
    output_payload = {
        "psi": psi_zero,
        #"model_params": params_zero,
        "energy": energy_zero,
        "average_energy": avg_energy,
        "observables": observables_zero#,
        #"average_observables": average_observables
    }
    
    n = np.array(observables_zero["charge_density"])
    d = np.array(observables_zero["double_occupancy"])
    C = np.array(observables_zero["spin_corr"])
    C2 = np.array(observables_zero["charge_corr"])
    B = np.array(observables_zero["B_matrix"])
    S_q_spin = np.array(observables_zero["S_q_spin"])
    S_q_charge = np.array(observables_zero["S_q_charge"])
    Adj1 = np.array(observables_zero["adj_1"])
    Adj2 = np.array(observables_zero["adj_2"])
    output = dict(t1=t1, t2=t2, U=U, filling=filling, Lx=Lx, Ly=Ly, n=n, d=d, C=C, C2=C2, B=B, Adj1=Adj1, Adj2=Adj2, energy=energy_zero, S_q_spin=S_q_spin, S_q_charge=S_q_charge)

    #return json.dumps(output_payload)
    return output
    


    
def compute_kagome_observables(ground_state: np.ndarray, num_sites: int, Lx: int, Ly: int, site_positions: np.ndarray, basis):
    """
    Computes Ground State Energy, Double Occupancy, Charge Correlation,
    Spin-Spin Correlation, and 2D Structure Factors for Kagome clusters
    within the constrained particle-conserving basis.
    
    Parameters:
        ground_state: Ground state eigenvector (dimension matches the constrained basis)
        num_sites: N (e.g., 3, 6, 9, 12)
        site_positions: Nx2 array of (x, y) coordinates for Kagome sites
        basis: The exact QuSpin basis object used to build the Hamiltonian
    """
    
    # 1 & 2. Build Sparse Number Operators n_i_up and n_i_down using QuSpin
    # This replaces the raw Pauli matrix approach and forces the operators 
    # to match the constrained dimension of the ground_state.
    n_up = []
    n_dn = []
    
    for i in range(num_sites):
        # Create constrained operators directly via QuSpin
        # "n|" means particle number operator for spin-up
        # "|n" means particle number operator for spin-down
        op_up = hamiltonian([["n|", [[1.0, i]]]], [], basis=basis, dtype=np.complex128, 
                            check_herm=False, check_symm=False, check_pcon=False)
        op_dn = hamiltonian([["|n", [[1.0, i]]]], [], basis=basis, dtype=np.complex128, 
                            check_herm=False, check_symm=False, check_pcon=False)
        
        # Convert to scipy sparse format so matrix math (@, +) works identically
        n_up.append(op_up.tocsr())
        n_dn.append(op_dn.tocsr())
        
    # 3. Double Occupancy Vector: <n_{i,up} * n_{i,dn}>
    double_occ = []
    for i in range(num_sites):
        D_op = n_up[i] @ n_dn[i]
        d_val = np.real(np.vdot(ground_state, D_op.dot(ground_state)))
        double_occ.append(float(d_val))

    #3.5 charge density:
    # Calculate expectation value: <psi | n | psi>
    #charge_density = []
    val_up = op_up.expt_value(ground_state).real
    val_dn = op_dn.expt_value(ground_state).real
        
    # Total charge at site i is the sum of up and down densities
    #charge_density.append(val_up + val_dn)
    charge_density = [
        np.real(np.vdot(ground_state, (n_up[i] + n_dn[i]).dot(ground_state)))
        for i in range(num_sites)
    ]

    # 4. Total Site Charge Operators N_i = n_{i,up} + n_{i,dn}
    N_op = [n_up[i] + n_dn[i] for i in range(num_sites)]
    
    # Charge Correlation Matrix (NxN)
    charge_corr = np.zeros((num_sites, num_sites))
    for i in range(num_sites):
        for j in range(num_sites):
            C_ij = N_op[i] @ N_op[j]
            charge_corr[i, j] = np.real(np.vdot(ground_state, C_ij.dot(ground_state)))

    # 5. Spin-Spin Correlation Matrix S_i . S_j = 3 * S^z_i S^z_j
    spin_corr = np.zeros((num_sites, num_sites))
    S_plus = []
    for i in range(num_sites):
        op = hamiltonian([["+|-", [[1.0, i, i]]]], [], basis=basis, dtype=np.complex128, check_herm=False, check_symm=False, check_pcon=False)
        S_plus.append(op.tocsr())
    S_minus = [Sp.conj().T for Sp in S_plus]

    for i in range(num_sites):
        S_z_i = 0.5 * (n_up[i] - n_dn[i])
        for j in range(num_sites):
            S_z_j = 0.5 * (n_up[j] - n_dn[j])
            #S_ij = (S_z_i @ S_z_j) + 0.5 * (S_plus[i] @ S_minus[j] + S_minus[i] @ S_plus[j])
            S_ij = 3.0 * (S_z_i @ S_z_j)
            spin_corr[i,j] = np.real(np.vdot(ground_state, S_ij.dot(ground_state)))

    # 6. 2D Spin Structure Factor S(q)
    # Example q-points in 2D Brillouin Zone
    momentum_density = 20
    qx = np.linspace(-np.pi, np.pi, momentum_density)
    qy = np.linspace(-np.pi, np.pi, momentum_density)
    QX, QY = np.meshgrid(qx, qy)
    
    # Flatten into a list of [qx, qy] coordinate pairs
    q_vectors = np.column_stack([QX.ravel(), QY.ravel()])

    # 6. 2D Spin Structure Factor S(q) over the dense grid
    spin_structure_factor = []
    for q in q_vectors:  # <--- Now iterating over the 400 grid points
        sq_val = 0.0
        for j in range(num_sites):
            for k in range(num_sites):
                r_jk = site_positions[j] - site_positions[k]
                phase = np.exp(-1j * np.dot(q, r_jk))
                sq_val += phase * spin_corr[j, k]
        spin_structure_factor.append(np.real(sq_val) / num_sites)
        
    # 7. 2D Charge Structure Factor S(q) over the dense grid
    charge_structure_factor = []
    for q in q_vectors:
        c_sq_val = 0.0
        for j in range(num_sites):
            for k in range(num_sites):
                r_jk = site_positions[j] - site_positions[k]
                phase = np.exp(-1j * np.dot(q, r_jk))
                c_sq_val += phase * charge_corr[j, k]
        charge_structure_factor.append(np.real(c_sq_val) / num_sites)

    # 8. Compute B_ij Matrix
    B_matrix = np.zeros((num_sites, num_sites))
    for i in range(num_sites):
        #diagonal of 1-particle density matrix is equal to the charge density
        B_matrix[i,i] =  charge_density[i]

        #calculate upper triangle and mirror (Bij == Bji)
        for j in range(i+1, num_sites):
            hoppings = [
                ["+-|", [[1.0, i, j], [1.0, j, i]]],
                ["|+-", [[1.0, i, j], [1.0, j, i]]]
            ]
            B_ij_op = hamiltonian(hoppings, [], basis=basis, dtype=np.complex128, 
                                  check_pcon=False, check_symm=False, check_herm=False)

            #compute expectation value:
            val = np.real(B_ij_op.expt_value(ground_state))
            #symmetrize matrix
            B_matrix[i,j] = val
            B_matrix[j,i] = val

    # 9. Adjacency matrix
    #L = int(np.sqrt(num_sites/3)) #assuming lattice shape is L*L e.g. 2x2 
    
    t1_bonds, t2_bonds = get_kagome_bonds(Lx, Ly)

    adj_1 = np.zeros((num_sites, num_sites))
    adj_2 = np.zeros((num_sites, num_sites))
    for i, j in t1_bonds:
        adj_1[i,j] = 1.0
        adj_1[j,i] = 1.0
    for i, j in t2_bonds:
        adj_2[i,j] = 1.0
        adj_2[j,i] = 1.0
    
    return {
        "double_occupancy": double_occ,
        "charge_corr": charge_corr.tolist(),
        "charge_density": charge_density,
        "spin_corr": spin_corr.tolist(),
        "S_q_spin": spin_structure_factor,
        "S_q_charge": charge_structure_factor,
        "q_vectors": q_vectors,
        "B_matrix": B_matrix.tolist(),
        "adj_1": adj_1.tolist(),
        "adj_2": adj_2.tolist()
    }

def make_dataset_from_folder(filepath, n_samples):
    data = []
    for i in range(n_samples):
        run_id = f"{i:03d}"
        h5_filepath = filepath + f"twelve_site_kagome_{run_id}.h5"
        with h5py.File(h5_filepath, 'r+') as f_h5:
            data_dict = {}
            for key in list(f_h5.keys()):
                data_dict[key] = f_h5[key][()]

        data.append(data_dict)
    return data

"""
kagome_cpt.py
Cluster Perturbation Theory (CPT) solver for the 2D Kagome Fermi-Hubbard model.
Extrapolates exact small-cluster QuSpin ED Green's functions (e.g., 1x1, 2x1, 3x1)
onto larger target lattices (e.g., 3x3 = 27 sites) using exact flat_index(r, c, s, Lx)
ordering compatible with KagomeCNN.
"""

 
 
# =============================================================================
# 1. LATTICE GEOMETRY & BOND TABLES (Aligned with flat_index(r, c, s, Lx))
# =============================================================================


 
 
def build_hopping_matrix(
    Lx: int,
    Ly: int,
    t1: float = 1.0,
    t2: float = 0.0,
    bc_x: str = "periodic",
    bc_y: str = "periodic",
) -> np.ndarray:
    """
    Construct the (3*Lx*Ly, 3*Lx*Ly) single-particle hopping matrix T_ij
    for H_kin = sum_{i,j,sigma} T_ij c^dag_{i,sigma} c_{j,sigma} (where T_ij = -t).
 
    Parameters
    ----------
    Lx, Ly : int
        Lattice dimensions in unit cells.
    t1, t2 : float
        Nearest-neighbor and next-nearest-neighbor hopping amplitudes.
    bc_x, bc_y : {'periodic', 'open'}
        Boundary conditions along x and y.
 
    Returns
    -------
    np.ndarray
        Real symmetric matrix of shape (3*Lx*Ly, 3*Lx*Ly).
    """
    num_sites = 3 * Lx * Ly
    T = np.zeros((num_sites, num_sites), dtype=np.float64)
 
    for bond_table, t_val in [(BOND_TABLE_T1, t1), (BOND_TABLE_T2, t2)]:
        if t_val == 0.0:
            continue
        adj = build_adjacency(Lx, Ly, bond_table=bond_table, bc_x=bc_x, bc_y=bc_y)
        for i, neighbors in adj.items():
            for j in neighbors:
                T[i, j] = -t_val
 
    return T
 
 
def build_cpt_tiling_and_V(
    Lx_c: int,
    Ly_c: int,
    Mx: int,
    My: int,
    t1: float = 1.0,
    t2: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Tile (Mx x My) copies of an (Lx_c x Ly_c) cluster onto a target
    (Mx*Lx_c x My*Ly_c) super-lattice and compute the inter-cluster hopping V.
 
    Boundary rule: periodic when L > 1 (and not tiled along that axis), open otherwise.
 
    Parameters
    ----------
    Lx_c, Ly_c : int
        Unit-cell dimensions of the base cluster solved in QuSpin ED.
    Mx, My : int
        Number of cluster copies tiled along x and y.
    t1, t2 : float
        Hopping amplitudes.
 
    Returns
    -------
    cluster_to_target : np.ndarray, shape (M, N_c)
        Maps (cluster_id, local_site) -> target_site index.
    T_cluster : np.ndarray, shape (N_c, N_c)
        Intra-cluster hopping matrix used to build the QuSpin Hamiltonian.
    T_target : np.ndarray, shape (N_target, N_target)
        Full target lattice hopping matrix.
    V : np.ndarray, shape (N_target, N_target)
        Inter-cluster perturbation matrix (T_target - T_tiled).
    """
    Lx_target = Mx * Lx_c
    Ly_target = My * Ly_c
    N_c = 3 * Lx_c * Ly_c
    N_target = 3 * Lx_target * Ly_target
    M = Mx * My
 
    target_bc_x = "periodic" if Lx_target > 1 else "open"
    target_bc_y = "periodic" if Ly_target > 1 else "open"
    cluster_bc_x = "periodic" if (Lx_c > 1 and Mx == 1) else "open"
    cluster_bc_y = "periodic" if (Ly_c > 1 and My == 1) else "open"
 
    T_cluster = build_hopping_matrix(
        Lx_c, Ly_c, t1=t1, t2=t2, bc_x=cluster_bc_x, bc_y=cluster_bc_y
    )
    T_target = build_hopping_matrix(
        Lx_target, Ly_target, t1=t1, t2=t2, bc_x=target_bc_x, bc_y=target_bc_y
    )
 
    cluster_to_target = np.zeros((M, N_c), dtype=np.int64)
    T_tiled = np.zeros((N_target, N_target), dtype=np.float64)
 
    for my in range(My):
        for mx in range(Mx):
            m_id = my * Mx + mx
            for r_loc in range(Ly_c):
                for c_loc in range(Lx_c):
                    for s in range(3):
                        loc_idx = flat_index(r_loc, c_loc, s, Lx_c)
                        r_glob = my * Ly_c + r_loc
                        c_glob = mx * Lx_c + c_loc
                        glob_idx = flat_index(r_glob, c_glob, s, Lx_target)
                        cluster_to_target[m_id, loc_idx] = glob_idx
 
            idx = cluster_to_target[m_id]
            T_tiled[np.ix_(idx, idx)] = T_cluster
 
    V = T_target - T_tiled
    verify_V_matrix(cluster_to_target, T_tiled, V)
    return cluster_to_target, T_cluster, T_target, V
 
 
def verify_V_matrix(
    cluster_to_target: np.ndarray,
    T_tiled: np.ndarray,
    V: np.ndarray,
) -> None:
    """
    Assert that V is symmetric and contains strictly inter-cluster hoppings
    with no intra-cluster leakage or false wrap-around subtractions.
    """
    assert np.allclose(V, V.T), "V must be symmetric."
    N_target = V.shape[0]
    site_to_cluster = np.empty(N_target, dtype=np.int64)
    for m_id in range(cluster_to_target.shape[0]):
        site_to_cluster[cluster_to_target[m_id]] = m_id
 
    for i, j in zip(*np.nonzero(V)):
        assert site_to_cluster[i] != site_to_cluster[j], (
            f"Intra-cluster bond leaked into V at ({i}, {j})."
        )
        assert T_tiled[i, j] == 0.0, (
            f"False wrap-around bond subtracted at ({i}, {j})."
        )
 
 
# =============================================================================
# 2. EXACT CLUSTER SOLVER & KRYLOV/LANCZOS LEHMANN GREEN'S FUNCTION
# =============================================================================
 
@dataclass
class ClusterGreensData:
    """
    Stores the Lehmann pole-residue representation of the exact cluster
    Green's function G_c(z) and degenerate-averaged local cluster observables.
    """
    N_c: int
    E0: float
    n_degenerate: int
    poles_up: np.ndarray       # shape (P_up,)
    residues_up: np.ndarray    # shape (P_up, N_c, N_c)
    poles_dn: np.ndarray       # shape (P_dn,)
    residues_dn: np.ndarray    # shape (P_dn, N_c, N_c)
    d_local: np.ndarray        # shape (N_c,) exact double occupancy <n_i,up n_i,dn>
    S_dot_S_local: np.ndarray  # shape (N_c, N_c) exact intra-cluster <S_i . S_j>
    nn_local: np.ndarray       # shape (N_c, N_c) exact intra-cluster <n_i n_j>
 
    def evaluate(self, z: complex) -> Tuple[np.ndarray, np.ndarray]:
        """
        Evaluate G_c^up(z) and G_c^dn(z) at a single complex frequency z = w + i*eta.
 
        Returns
        -------
        Gc_up, Gc_dn : np.ndarray, shape (N_c, N_c), dtype complex128
        """
        denom_up = z - self.poles_up
        Gc_up = np.einsum("p,pij->ij", 1.0 / denom_up, self.residues_up)
 
        denom_dn = z - self.poles_dn
        Gc_dn = np.einsum("p,pij->ij", 1.0 / denom_dn, self.residues_dn)
        return Gc_up, Gc_dn
 
 
def _lanczos_ritz_basis(
    H_op: hamiltonian,
    v0: np.ndarray,
    max_iter: int = 300,
    tol: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run Lanczos tridiagonalization with full modified Gram-Schmidt
    re-orthogonalization starting from normalized vector v0.
 
    Returns
    -------
    theta : np.ndarray, shape (m,)
        Ritz eigenvalues of the Krylov subspace.
    u0 : np.ndarray, shape (m,)
        First row of Ritz eigenvectors <q_0 | r_k>.
    R_vecs : np.ndarray, shape (dim, m)
        Orthonormal Ritz eigenvectors |r_k> in the Hilbert space.
    """
    dim = v0.shape[0]
    m_max = min(max_iter, dim)
    Q = np.zeros((dim, m_max), dtype=np.float64)
    alphas = np.zeros(m_max, dtype=np.float64)
    betas = np.zeros(m_max, dtype=np.float64)
 
    q = v0 / np.linalg.norm(v0)
    Q[:, 0] = q
    m_actual = 0
 
    for k in range(m_max):
        m_actual = k + 1
        w = H_op.dot(q)
        alpha = float(np.dot(q, w))
        alphas[k] = alpha
        w = w - alpha * q - (betas[k - 1] * Q[:, k - 1] if k > 0 else 0.0)
 
        # Full Gram-Schmidt re-orthogonalization prevents ghost eigenvalues
        for _ in range(2):
            proj = Q[:, :m_actual].T @ w
            w -= Q[:, :m_actual] @ proj
 
        beta = float(np.linalg.norm(w))
        if beta < tol or m_actual == m_max:
            break
        betas[k] = beta
        q = w / beta
        Q[:, k + 1] = q
 
    alphas = alphas[:m_actual]
    betas = betas[: m_actual - 1]
    Q = Q[:, :m_actual]
 
    if m_actual == 1:
        theta = alphas.copy()
        U = np.ones((1, 1), dtype=np.float64)
    else:
        theta, U = la.eigh_tridiagonal(alphas, betas)
 
    R_vecs = Q @ U
    return theta, U[0, :], R_vecs
 
 
def compute_cluster_greens_function(
    T_cluster: np.ndarray,
    U: float,
    N_up: int,
    N_dn: int,
    krylov_dim: int = 300,
    deg_tol: float = 1e-8,
    k_deg: int = 6,
) -> ClusterGreensData:
    """
    Solve the isolated cluster in QuSpin ED, average over any degenerate
    ground-state manifold, and extract the Lehmann pole-residue expansion
    of G_c^up(z) and G_c^dn(z) via Krylov/Lanczos diagonalization.
 
    Parameters
    ----------
    T_cluster : np.ndarray, shape (N_c, N_c)
        Single-particle hopping matrix for the isolated cluster.
    U : float
        On-site Hubbard interaction strength.
    N_up, N_dn : int
        Number of spin-up and spin-down electrons in the cluster ground state.
    krylov_dim : int
        Maximum number of Lanczos iterations per starting site.
    deg_tol : float
        Energy tolerance for identifying degenerate ground states.
    k_deg : int
        Number of lowest eigenstates requested from Lanczos eigsh.
 
    Returns
    -------
    ClusterGreensData
        Container holding poles, residue matrices, and exact local observables.
    """
    N_c = T_cluster.shape[0]
    no_checks = dict(check_pcon=False, check_symm=False, check_herm=False)
 
    hop_list = [
        [float(T_cluster[i, j]), i, j]
        for i in range(N_c)
        for j in range(N_c)
        if T_cluster[i, j] != 0.0
    ]
    static = [["+-|", hop_list], ["|+-", hop_list]]
    if U != 0.0:
        static.append(["n|n", [[float(U), i, i] for i in range(N_c)]])
 
    # 1. Ground-state manifold in (N_up, N_dn)
    basis_0 = spinful_fermion_basis_general(N=N_c, Nf=(N_up, N_dn))
    H_0 = hamiltonian(static, [], basis=basis_0, dtype=np.float64, **no_checks)
 
    if basis_0.Ns <= 400:
        evals, evecs = H_0.eigh()
    else:
        k_req = min(k_deg, basis_0.Ns - 2)
        evals, evecs = H_0.eigsh(k=k_req, which="SA")
        order = np.argsort(evals)
        evals, evecs = evals[order], evecs[:, order]
 
    E0 = float(evals[0])
    deg_mask = np.abs(evals - E0) < deg_tol
    psi_deg = [evecs[:, idx] for idx in np.where(deg_mask)[0]]
    n_deg = len(psi_deg)
 
    # 2. Exact degenerate-averaged local two-body cluster observables
    d_local = np.zeros(N_c, dtype=np.float64)
    S_dot_S_local = np.zeros((N_c, N_c), dtype=np.float64)
    nn_local = np.zeros((N_c, N_c), dtype=np.float64)
 
    for i in range(N_c):
        op_d = hamiltonian([["n|n", [[1.0, i, i]]]], [], basis=basis_0, dtype=np.float64, **no_checks)
        d_local[i] = np.mean([float(np.real(op_d.expt_value(psi))) for psi in psi_deg])
 
        for j in range(i, N_c):
            # <n_i n_j> = <(n_i,up + n_i,dn)(n_j,up + n_j,dn)>
            nn_terms = [
                ["n|n", [[1.0, i, j], [1.0, j, i]]],
            ]
            if i == j:
                nn_terms.extend([["n|", [[1.0, i]]], ["|n", [[1.0, i]]]])
            else:
                # For i != j, n_{i,s} n_{j,s} can be written via two number operators
                nn_terms.extend([
                    ["+-|+-", []],  # placeholder cleared below
                ])
            # Construct <n_i n_j> cleanly via diagonal basis bit counts
            st = basis_0.states.astype(np.int64)
            n_up_i = (st >> (2 * N_c - 1 - i)) & 1
            n_dn_i = (st >> (N_c - 1 - i)) & 1
            n_up_j = (st >> (2 * N_c - 1 - j)) & 1
            n_dn_j = (st >> (N_c - 1 - j)) & 1
            ni_nj_diag = (n_up_i + n_dn_i) * (n_up_j + n_dn_j)
            val_nn = np.mean([float(np.sum((psi ** 2) * ni_nj_diag)) for psi in psi_deg])
            nn_local[i, j] = nn_local[j, i] = val_nn
 
            # <S_i . S_j> = <Sz_i Sz_j> + 0.5 * (<S+_i S-_j> + <S-_i S+_j>)
            sz_i = 0.5 * (n_up_i - n_dn_i)
            sz_j = 0.5 * (n_up_j - n_dn_j)
            val_sz = np.mean([float(np.sum((psi ** 2) * sz_i * sz_j)) for psi in psi_deg])
            if i == j:
                val_sxy = np.mean([
                    float(np.sum((psi ** 2) * 0.5 * (n_up_i * (1 - n_dn_i) + n_dn_i * (1 - n_up_i))))
                    for psi in psi_deg
                ])
            else:
                op_flip = hamiltonian(
                    [["+-|-+", [[0.5, i, j, i, j], [0.5, j, i, j, i]]]],
                    [],
                    basis=basis_0,
                    dtype=np.float64,
                    **no_checks,
                )
                val_sxy = np.mean([float(np.real(op_flip.expt_value(psi))) for psi in psi_deg])
            S_dot_S_local[i, j] = S_dot_S_local[j, i] = val_sz + val_sxy
 
    # 3. Helper to build poles & residues for a given spin channel
    def _build_spin_lehmann(spin: str) -> Tuple[np.ndarray, np.ndarray]:
        poles_list: List[np.ndarray] = []
        res_list: List[np.ndarray] = []
 
        if spin == "up":
            nf_plus, op_plus = (N_up + 1, N_dn), "+|"
            nf_minus, op_minus = (N_up - 1, N_dn), "-|"
        else:
            nf_plus, op_plus = (N_up, N_dn + 1), "|+"
            nf_minus, op_minus = (N_up, N_dn - 1), "|-"
 
        # Particle-addition sector: G^>(z)
        if nf_plus[0] <= N_c and nf_plus[1] <= N_c:
            basis_p = spinful_fermion_basis_general(N=N_c, Nf=nf_plus)
            H_p = hamiltonian(static, [], basis=basis_p, dtype=np.float64, **no_checks)
 
            for psi in psi_deg:
                V_plus = np.column_stack([
                    basis_p.Op_shift_sector(basis_0, [[op_plus, [i], 1.0]], psi)
                    for i in range(N_c)
                ])
                for i in range(N_c):
                    norm_i = float(np.linalg.norm(V_plus[:, i]))
                    if norm_i < 1e-12:
                        continue
                    theta, u0, R_vecs = _lanczos_ritz_basis(
                        H_p, V_plus[:, i], max_iter=krylov_dim
                    )
                    # <r_k | v_j^+> for all j in 0..N_c-1
                    proj_j = V_plus.T @ R_vecs  # (N_c, m)
                    m = theta.shape[0]
                    res = np.zeros((m, N_c, N_c), dtype=np.float64)
                    # Weight = (1/n_deg) * <v_i^+ | r_k> <r_k | v_j^+>
                    w_ik = (norm_i / n_deg) * u0  # (m,)
                    res[:, i, :] = w_ik[:, None] * proj_j.T
                    res = 0.5 * (res + np.swapaxes(res, 1, 2))
 
                    poles_list.append(theta - E0)
                    res_list.append(res)
 
        # Hole-addition sector: G^<(z)
        if nf_minus[0] >= 0 and nf_minus[1] >= 0:
            basis_m = spinful_fermion_basis_general(N=N_c, Nf=nf_minus)
            H_m = hamiltonian(static, [], basis=basis_m, dtype=np.float64, **no_checks)
 
            for psi in psi_deg:
                V_minus = np.column_stack([
                    basis_m.Op_shift_sector(basis_0, [[op_minus, [j], 1.0]], psi)
                    for j in range(N_c)
                ])
                for j in range(N_c):
                    norm_j = float(np.linalg.norm(V_minus[:, j]))
                    if norm_j < 1e-12:
                        continue
                    theta, u0, R_vecs = _lanczos_ritz_basis(
                        H_m, V_minus[:, j], max_iter=krylov_dim
                    )
                    proj_i = V_minus.T @ R_vecs  # (N_c, m)
                    m = theta.shape[0]
                    res = np.zeros((m, N_c, N_c), dtype=np.float64)
                    w_jk = (norm_j / n_deg) * u0  # (m,)
                    res[:, :, j] = w_jk[:, None] * proj_i.T
                    res = 0.5 * (res + np.swapaxes(res, 1, 2))
 
                    poles_list.append(-(theta - E0))
                    res_list.append(res)
 
        poles = np.concatenate(poles_list, axis=0)
        residues = np.concatenate(res_list, axis=0)
 
        # Verify anticommutation spectral sum rule: sum_p R_p == I_{N_c}
        sum_rule = residues.sum(axis=0)
        assert np.allclose(sum_rule, np.eye(N_c), atol=1e-5), (
            f"Spectral sum rule violated (max err={np.max(np.abs(sum_rule - np.eye(N_c))):.2e})"
        )
        return poles, residues
 
    poles_up, res_up = _build_spin_lehmann("up")
    if N_up == N_dn:
        # Exact spin-rotation symmetry when N_up == N_dn
        poles_dn, res_dn = _build_spin_lehmann("dn")
        poles_all = np.concatenate([poles_up, poles_dn], axis=0)
        res_all = 0.5 * np.concatenate([res_up, res_dn], axis=0)
        poles_up = poles_dn = poles_all
        res_up = res_dn = res_all
    else:
        poles_dn, res_dn = _build_spin_lehmann("dn")
 
    return ClusterGreensData(
        N_c=N_c,
        E0=E0,
        n_degenerate=n_deg,
        poles_up=poles_up,
        residues_up=res_up,
        poles_dn=poles_dn,
        residues_dn=res_dn,
        d_local=d_local,
        S_dot_S_local=S_dot_S_local,
        nn_local=nn_local,
    )
 
 
# =============================================================================
# 3. DYSON STITCHING & OBSERVABLE EXTRACTION
# =============================================================================
 
def cpt_dyson_step(
    z: complex,
    cluster_data: ClusterGreensData,
    cluster_to_target: np.ndarray,
    V: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Assemble block-diagonal G_c(z) on the target lattice and solve the CPT
    Dyson equation: G(z) = G_c(z) [I - V G_c(z)]^{-1}.
 
    Parameters
    ----------
    z : complex
        Complex frequency point (Im(z) > 0).
    cluster_data : ClusterGreensData
        Lehmann representation of the isolated cluster Green's function.
    cluster_to_target : np.ndarray, shape (M, N_c)
        Site mapping from each cluster copy to target lattice indices.
    V : np.ndarray, shape (N_target, N_target)
        Inter-cluster hopping matrix.
 
    Returns
    -------
    G_up, G_dn : np.ndarray, shape (N_target, N_target), dtype complex128
        Stitched target-lattice Green's function matrices.
    """
    N_target = V.shape[0]
    eye = np.eye(N_target, dtype=np.complex128)
    Gc_up_loc, Gc_dn_loc = cluster_data.evaluate(z)
 
    Gc_up = np.zeros((N_target, N_target), dtype=np.complex128)
    Gc_dn = np.zeros((N_target, N_target), dtype=np.complex128)
    for m_id in range(cluster_to_target.shape[0]):
        idx = cluster_to_target[m_id]
        Gc_up[np.ix_(idx, idx)] = Gc_up_loc
        Gc_dn[np.ix_(idx, idx)] = Gc_dn_loc
 
    # Solve (I - V G_c)^T G^T = G_c^T to avoid inverting near-singular G_c
    G_up = la.solve((eye - V @ Gc_up).T, Gc_up.T).T
    G_dn = la.solve((eye - V @ Gc_dn).T, Gc_dn.T).T
    return G_up, G_dn
 
 
def integrate_cpt_density_matrix(
    cluster_data: ClusterGreensData,
    cluster_to_target: np.ndarray,
    V: np.ndarray,
    mu: float = 0.0,
    e_min: float = -25.0,
    n_quad: int = 48,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the ground-state single-particle density matrices
    rho^sigma_{ij} = <c^dag_{i,sigma} c_{j,sigma}> via Gauss-Legendre
    quadrature along a semicircular contour in the upper complex half-plane.
 
    Parameters
    ----------
    cluster_data : ClusterGreensData
        Cluster Green's function data.
    cluster_to_target : np.ndarray, shape (M, N_c)
        Cluster-to-target site mapping.
    V : np.ndarray, shape (N_target, N_target)
        Inter-cluster hopping matrix.
    mu : float
        Chemical potential upper integration limit.
    e_min : float
        Lower bound well below the bottom of the single-particle spectrum.
    n_quad : int
        Number of Gauss-Legendre contour quadrature points.
 
    Returns
    -------
    rho_up, rho_dn : np.ndarray, shape (N_target, N_target), dtype float64
        Single-particle density matrices <c^dag_i c_j>.
    """
    N_target = V.shape[0]
    center = 0.5 * (mu + e_min)
    radius = 0.5 * (mu - e_min)
 
    # Map Gauss-Legendre nodes x in [-1, 1] -> theta in [0, pi]
    x_nodes, w_nodes = np.polynomial.legendre.leggauss(n_quad)
    thetas = 0.5 * np.pi * (x_nodes + 1.0)
    dtheta = 0.5 * np.pi * w_nodes
 
    rho_up = np.zeros((N_target, N_target), dtype=np.float64)
    rho_dn = np.zeros((N_target, N_target), dtype=np.float64)
 
    for theta, wt in zip(thetas, dtheta):
        exp_it = np.exp(1j * theta)
        z = center + radius * exp_it
        dz = 1j * radius * exp_it  # dz/dtheta
 
        G_up, G_dn = cpt_dyson_step(z, cluster_data, cluster_to_target, V)
        # Note: <c^dag_i c_j> = rho_ij = (1/pi) Im \int_0^pi G_ji(z(theta)) dz
        rho_up += (wt / np.pi) * np.imag(G_up.T * dz)
        rho_dn += (wt / np.pi) * np.imag(G_dn.T * dz)
 
    rho_up = 0.5 * (rho_up + rho_up.T)
    rho_dn = 0.5 * (rho_dn + rho_dn.T)
    return rho_up, rho_dn
 
 
def run_cpt_simulation(
    Lx_c: int,
    Ly_c: int,
    Mx: int,
    My: int,
    t1: float = 1.0,
    t2: float = 0.0,
    U: float = 4.0,
    N_up_c: Optional[int] = None,
    N_dn_c: Optional[int] = None,
    tune_mu: bool = True,
    n_quad: int = 400,
    krylov_dim: int = 300,
    omega_grid: Optional[np.ndarray] = None,
    eta: float = 0.1,
) -> Dict[str, np.ndarray]:
    """
    End-to-end CPT solver extrapolating an (Lx_c x Ly_c) Kagome cluster
    onto an (Mx*Lx_c x My*Ly_c) target super-lattice.
 
    Parameters
    ----------
    Lx_c, Ly_c : int
        Cluster unit-cell dimensions (e.g., 3, 1 for a 9-site strip).
    Mx, My : int
        Super-lattice tiling multipliers (e.g., 1, 3 for a 3x3 = 27-site target).
    t1, t2 : float
        Nearest-neighbor and next-nearest-neighbor hopping amplitudes.
    U : float
        On-site Hubbard repulsion.
    N_up_c, N_dn_c : int, optional
        Cluster spin-up and spin-down counts. Defaults to half-filling.
    tune_mu : bool
        If True, tunes chemical potential mu via bisection so total particle
        number matches M * (N_up_c + N_dn_c).
    n_quad : int
        Contour quadrature order for ground-state observables.
    krylov_dim : int
        Lanczos Krylov subspace dimension.
    omega_grid : np.ndarray, optional
        Real frequency grid for computing local/total DOS A(omega).
    eta : float
        Lorentzian broadening for real-axis spectral evaluation.
 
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
    """
    N_c = 3 * Lx_c * Ly_c
    M = Mx * My
    N_target = M * N_c
 
    if N_up_c is None:
        N_up_c = (N_c + 1) // 2
    if N_dn_c is None:
        N_dn_c = N_c // 2
    target_electrons = float(M * (N_up_c + N_dn_c))
 
    # Step 1: Lattice tiling and inter-cluster hopping matrix V
    c2t, T_cluster, T_target, V = build_cpt_tiling_and_V(
        Lx_c=Lx_c, Ly_c=Ly_c, Mx=Mx, My=My, t1=t1, t2=t2
    )
 
    # Step 2: Exact cluster Green's function poles/residues
    cluster_data = compute_cluster_greens_function(
        T_cluster=T_cluster, U=U, N_up=N_up_c, N_dn=N_dn_c, krylov_dim=krylov_dim
    )
 
    # Automatic lower energy contour bound well below all poles & bandwidth
    min_pole = min(np.min(cluster_data.poles_up), np.min(cluster_data.poles_dn))
    e_min = float(min_pole - 6.0 * (abs(t1) + abs(t2)) - 5.0)
 
    # Step 3: Tune chemical potential mu if requested
    mu = 0.0
    if tune_mu:
        def particle_residual(mu_trial: float) -> float:
            ru, rd = integrate_cpt_density_matrix(
                cluster_data, c2t, V, mu=mu_trial, e_min=e_min, n_quad=n_quad
            )
            return float(np.trace(ru) + np.trace(rd) - target_electrons)
 
        # Bracket mu around [-W, +W]
        band_scale = 4.0 * (abs(t1) + abs(t2)) + abs(U) + 2.0
        f_low = particle_residual(-band_scale)
        f_high = particle_residual(+band_scale)
        if f_low * f_high <= 0.0:
            mu = float(opt.brentq(particle_residual, -band_scale, band_scale, xtol=1e-5))
 
    # Step 4: Integrate ground-state density matrices
    rho_up, rho_dn = integrate_cpt_density_matrix(
        cluster_data, c2t, V, mu=mu, e_min=e_min, n_quad=n_quad
    )
    n_tot = np.diag(rho_up) + np.diag(rho_dn)
    if tune_mu and abs(n_tot.sum() - target_electrons) > 1e-3:
        print(f"WARNING: N = {n_tot.sum():.4f}, target {target_electrons}; mu is on or near a pole.")
 
    # Step 5: Assemble local & two-point observables in target flat_index order
    d_target = np.zeros(N_target, dtype=np.float64)
    C_spin = np.zeros((N_target, N_target), dtype=np.float64)
    C_charge = np.zeros((N_target, N_target), dtype=np.float64)
 
    # Inter-cluster baseline correlations from Wick contraction of stitched rho
    # <n_i n_j>_Wick = n_i n_j - |rho_up_ij|^2 - |rho_dn_ij|^2  (for i != j)
    # <S_i . S_j>_Wick = 0.25*(n_up_i - n_dn_i)(n_up_j - n_dn_j) - 0.75*(|rho_up_ij|^2 + |rho_dn_ij|^2)
    sz_loc = 0.5 * (np.diag(rho_up) - np.diag(rho_dn))
    C_charge = np.outer(n_tot, n_tot) - (rho_up ** 2 + rho_dn ** 2)
    C_spin = np.outer(sz_loc, sz_loc) - 0.75 * (rho_up ** 2 + rho_dn ** 2)
 
    # Overwrite intra-cluster blocks & diagonals with exact cluster two-body observables
    for m_id in range(M):
        idx = c2t[m_id]
        d_target[idx] = cluster_data.d_local
        C_spin[np.ix_(idx, idx)] = cluster_data.S_dot_S_local
        C_charge[np.ix_(idx, idx)] = cluster_data.nn_local
 
    # Enforce exact on-site diagonal identities
    np.fill_diagonal(C_spin, 0.75 * (n_tot - 2.0 * d_target))
    np.fill_diagonal(C_charge, n_tot + 2.0 * d_target)
 
    E_kin = float(np.sum(T_target * (rho_up + rho_dn)))
    E_tot = float(E_kin + U * np.sum(d_target))
 
    results: Dict[str, np.ndarray] = {
        "n": n_tot,
        "d": d_target,
        "rho_up": rho_up,
        "rho_dn": rho_dn,
        "C_spin": C_spin,
        "C_charge": C_charge,
        "E_kin": np.array(E_kin),
        "E_tot": np.array(E_tot),
        "mu": np.array(mu),
    }
 
    if omega_grid is not None:
        dos = np.zeros_like(omega_grid, dtype=np.float64)
        for idx_w, w in enumerate(omega_grid):
            Gu, Gd = cpt_dyson_step(w + 1j * eta, cluster_data, c2t, V)
            dos[idx_w] = -np.imag(np.trace(Gu) + np.trace(Gd)) / (np.pi * N_target)
        results["dos"] = dos
 
    return results