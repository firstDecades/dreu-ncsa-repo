import csv
import gc
import os
import re
import time
import h5py
import numpy as np

from ED_CPT_script import solve_exact_diagonalization


def get_next_index(output_dir: str, prefix: str) -> int:
    """Scan output_dir for existing '<prefix>_XXXXX.h5' files and return next index."""
    if not os.path.isdir(output_dir):
        return 0
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)\.h5$")
    max_idx = -1
    for fname in os.listdir(output_dir):
        match = pattern.match(fname)
        if match:
            max_idx = max(max_idx, int(match.group(1)))
    return max_idx + 1


def main():
    output_dir = "../kagome_h5"
    os.makedirs(output_dir, exist_ok=True)

    Lx, Ly = 2, 2
    N_sites = 3 * Lx * Ly
    prefix = "twelve_site_kagome"
    csv_file = os.path.join(output_dir, "twelve_sites_index.csv")

    U_values = np.round(np.arange(1.0, 8.05, 0.1), 2)
    t1_values = np.round(np.arange(0.1, 2.05, 0.1), 2)
    filling_values = np.round(np.arange(0.5, 1.55, 0.1), 2)
    t2 = 0.0

    # Write CSV header only if the file does not yet exist
    write_header = not os.path.isfile(csv_file) or os.path.getsize(csv_file) == 0
    with open(csv_file, mode="a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                "Run_ID", "Lx", "Ly", "N_sites", "t1", "t2", "U",
                "Target_Filling", "N_elec", "Energy", "Converged", "Duration_sec"
            ])

    sample_idx = get_next_index(output_dir, prefix)
    total_configs = len(U_values) * len(t1_values) * len(filling_values)
    print(f"Starting 2x2 ED generation ({total_configs} configs) starting at index {sample_idx:05d}...")

    for U in U_values:
        for t1 in t1_values:
            for filling in filling_values:
                U_val = float(U)
                t1_val = float(t1)
                fill_val = float(filling)
                N_elec = int(round(N_sites * fill_val))

                # Increment index if file already exists
                while os.path.exists(os.path.join(output_dir, f"{prefix}_{sample_idx:05d}.h5")):
                    sample_idx += 1
                run_id = f"{prefix}_{sample_idx:05d}"
                h5_filepath = os.path.join(output_dir, f"{run_id}.h5")

                start_time = time.time()
                energy = np.nan
                converged = False

                try:
                    obs = solve_exact_diagonalization(
                        Lx=Lx, Ly=Ly, U=U_val, filling=fill_val, t=t1_val
                    )
                    energy = float(obs["energy"])
                    converged = True

                    with h5py.File(h5_filepath, "w") as f:
                        f.create_dataset("U", data=U_val)
                        f.create_dataset("t1", data=t1_val)
                        f.create_dataset("t2", data=t2)
                        f.create_dataset("filling", data=fill_val)
                        f.create_dataset("L", data=Lx)
                        f.create_dataset("Lx", data=Lx)
                        f.create_dataset("Ly", data=Ly)
                        f.create_dataset("n", data=np.asarray(obs["n"], dtype=np.float64))
                        f.create_dataset("d", data=np.asarray(obs["d"], dtype=np.float64))
                        f.create_dataset("C", data=np.asarray(obs["C"], dtype=np.float64))
                        f.create_dataset("C2", data=np.asarray(obs["C2"], dtype=np.float64))
                        f.create_dataset("energy", data=energy)
                        f.create_dataset("S_q_spin", data=np.asarray(obs["S_q_spin"], dtype=np.float64))
                        f.create_dataset("S_q_charge", data=np.asarray(obs["S_q_charge"], dtype=np.float64))

                    sample_idx += 1

                except Exception as e:
                    print(f"Warning: {run_id} (U={U_val}, t1={t1_val}, n={fill_val}) failed: {e}")
                    converged = False

                duration = time.time() - start_time
                with open(csv_file, mode="a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        run_id, Lx, Ly, N_sites, t1_val, t2, U_val,
                        fill_val, N_elec, energy, converged, round(duration, 4)
                    ])

                gc.collect()


if __name__ == "__main__":
    main()