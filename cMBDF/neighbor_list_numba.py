"""
Numba-compiled periodic neighbor list.

Replaces ASE NeighborList with a pure Numba implementation for speed.
Uses fractional coordinates and image cell enumeration.

Drop-in replacement for build_neighbor_data in cMBDF_periodic.py.
"""
import numpy as np
import numba as nb


@nb.jit(nopython=True)
def _build_neighbor_list(positions, cell, inv_cell, pbc, cutoff, n_atoms):
    """
    Core neighbor list construction in Numba.

    For each atom i, finds all atoms j (including periodic images) within cutoff.

    Args:
        positions: (n_atoms, 3) Cartesian coordinates
        cell: (3, 3) lattice vectors (rows)
        inv_cell: (3, 3) inverse of cell matrix
        pbc: (3,) bool array — periodic in each direction
        cutoff: radial cutoff
        n_atoms: number of atoms

    Returns:
        idx_i, idx_j: (n_pairs,) int arrays of atom indices
        disp_vec: (n_pairs, 3) displacement vectors (i -> j with image)
        dist: (n_pairs,) distances
        shifts: (n_pairs, 3) int64 image shift vectors (nx, ny, nz)
    """
    # Compute perpendicular face heights (how many image shells are needed)
    rec = np.zeros(3)
    for d in range(3):
        d1 = (d + 1) % 3
        d2 = (d + 2) % 3
        cross = np.array([
            cell[d1, 1] * cell[d2, 2] - cell[d1, 2] * cell[d2, 1],
            cell[d1, 2] * cell[d2, 0] - cell[d1, 0] * cell[d2, 2],
            cell[d1, 0] * cell[d2, 1] - cell[d1, 1] * cell[d2, 0]
        ])
        vol_comp = abs(cell[d, 0] * cross[0] + cell[d, 1] * cross[1] + cell[d, 2] * cross[2])
        cross_norm = np.sqrt(cross[0]**2 + cross[1]**2 + cross[2]**2)
        if cross_norm > 0:
            height = vol_comp / cross_norm
        else:
            height = cutoff + 1.0  # degenerate cell, skip this direction
        rec[d] = height

    # Wrap fractional coordinates to account for atoms outside the home cell
    # when estimating n_images; compute max span in fractional coords
    n_images = np.zeros(3, dtype=np.int64)
    for d in range(3):
        if pbc[d]:
            n_images[d] = int(np.ceil(cutoff / rec[d])) + 1
        else:
            n_images[d] = 0

    # Pre-allocate output arrays (generous initial size, will grow if needed)
    max_pairs = n_atoms * n_atoms * (2 * n_images[0] + 1) * (2 * n_images[1] + 1) * (2 * n_images[2] + 1)
    max_pairs = max(min(max_pairs, n_atoms * 500), 16)

    out_i = np.zeros(max_pairs, dtype=np.int64)
    out_j = np.zeros(max_pairs, dtype=np.int64)
    out_disp = np.zeros((max_pairs, 3), dtype=np.float64)
    out_dist = np.zeros(max_pairs, dtype=np.float64)
    out_shifts = np.zeros((max_pairs, 3), dtype=np.int64)
    count = 0

    for i in range(n_atoms):
        pos_i = positions[i]

        for j in range(n_atoms):
            pos_j = positions[j]
            base_disp = pos_j - pos_i

            # Center integer image search around minimum-image offset so unwrapped
            # coordinates (atoms outside the [0, 1) unit cell) are always handled
            cx = 0
            cy = 0
            cz = 0
            if pbc[0]:
                df0 = (base_disp[0] * inv_cell[0, 0]
                       + base_disp[1] * inv_cell[1, 0]
                       + base_disp[2] * inv_cell[2, 0])
                cx = -int(np.round(df0))
            if pbc[1]:
                df1 = (base_disp[0] * inv_cell[0, 1]
                       + base_disp[1] * inv_cell[1, 1]
                       + base_disp[2] * inv_cell[2, 1])
                cy = -int(np.round(df1))
            if pbc[2]:
                df2 = (base_disp[0] * inv_cell[0, 2]
                       + base_disp[1] * inv_cell[1, 2]
                       + base_disp[2] * inv_cell[2, 2])
                cz = -int(np.round(df2))

            for nx in range(cx - n_images[0], cx + n_images[0] + 1):
                for ny in range(cy - n_images[1], cy + n_images[1] + 1):
                    for nz in range(cz - n_images[2], cz + n_images[2] + 1):
                        # Skip self-interaction in the home cell
                        if i == j and nx == 0 and ny == 0 and nz == 0:
                            continue

                        # Image shift in Cartesian
                        shift = (np.float64(nx) * cell[0]
                                 + np.float64(ny) * cell[1]
                                 + np.float64(nz) * cell[2])
                        disp = base_disp + shift

                        d = np.sqrt(disp[0]**2 + disp[1]**2 + disp[2]**2)

                        if d < cutoff and d > 1e-10:
                            if count >= max_pairs:
                                new_max = max_pairs * 2
                                new_i = np.zeros(new_max, dtype=np.int64)
                                new_j = np.zeros(new_max, dtype=np.int64)
                                new_disp = np.zeros((new_max, 3), dtype=np.float64)
                                new_dist = np.zeros(new_max, dtype=np.float64)
                                new_shifts = np.zeros((new_max, 3), dtype=np.int64)
                                new_i[:max_pairs] = out_i
                                new_j[:max_pairs] = out_j
                                new_disp[:max_pairs] = out_disp
                                new_dist[:max_pairs] = out_dist
                                new_shifts[:max_pairs] = out_shifts
                                out_i = new_i
                                out_j = new_j
                                out_disp = new_disp
                                out_dist = new_dist
                                out_shifts = new_shifts
                                max_pairs = new_max

                            out_i[count] = i
                            out_j[count] = j
                            out_disp[count] = disp
                            out_dist[count] = d
                            out_shifts[count, 0] = nx
                            out_shifts[count, 1] = ny
                            out_shifts[count, 2] = nz
                            count += 1

    return (out_i[:count], out_j[:count], out_disp[:count],
            out_dist[:count], out_shifts[:count])


def build_neighbor_data_numba_with_shifts(charges, coords, cell, pbc, cutoff_r):
    """
    Build neighbor list for a periodic structure using Numba, including integer
    lattice shift vectors S (useful for differentiable coordinates/cell in PyTorch).

    Returns:
        idx_i:          (n_pairs,) int64 array
        idx_j:          (n_pairs,) int64 array
        nbr_pos:        (n_pairs, 3) float64 array — image-shifted positions
        disp_vec:       (n_pairs, 3) float64 array — displacement vectors (i -> j)
        dist:           (n_pairs,) float64 array — distances
        pair_offsets:   (n_atoms+1,) int64 array — per-atom pair ranges
        shifts:         (n_pairs, 3) int64 array — integer image shifts
    """
    n_atoms = len(charges)
    cell = np.asarray(cell, dtype=np.float64)
    coords = np.asarray(coords, dtype=np.float64)

    if isinstance(pbc, bool):
        pbc_arr = np.array([pbc, pbc, pbc], dtype=np.bool_)
    else:
        pbc_arr = np.array(pbc, dtype=np.bool_)

    inv_cell = np.linalg.inv(cell) if abs(np.linalg.det(cell)) > 1e-12 else np.eye(3)

    idx_i, idx_j, disp_vec, dist, shifts = _build_neighbor_list(
        coords, cell, inv_cell, pbc_arr, cutoff_r, n_atoms)

    # Sort by i for CSR-style per-atom access
    order = np.argsort(idx_i, kind='stable')
    idx_i = idx_i[order]
    idx_j = idx_j[order]
    disp_vec = disp_vec[order]
    dist = dist[order]
    shifts = shifts[order]

    nbr_pos = coords[idx_i] + disp_vec

    pair_offsets = np.zeros(n_atoms + 1, dtype=np.int64)
    if len(idx_i) > 0:
        counts = np.bincount(idx_i, minlength=n_atoms)
        np.cumsum(counts, out=pair_offsets[1:])

    return (idx_i.astype(np.int64),
            idx_j.astype(np.int64),
            nbr_pos.astype(np.float64),
            disp_vec.astype(np.float64),
            dist.astype(np.float64),
            pair_offsets,
            shifts.astype(np.int64))


def build_neighbor_data_numba(charges, coords, cell, pbc, cutoff_r):
    """
    Build neighbor list for a periodic structure using Numba.

    Drop-in replacement for build_neighbor_data (ASE version) in cMBDF_periodic.py.

    Returns:
        neighbor_j:     (n_pairs,) int array
        neighbor_pos:   (n_pairs, 3) float array — image-shifted positions
        neighbor_rij:   (n_pairs, 3) float array — displacement vectors
        neighbor_dist:  (n_pairs,) float array — distances
        pair_offsets:   (n_atoms+1,) int array — per-atom pair ranges
    """
    _, idx_j, nbr_pos, disp_vec, dist, pair_offsets, _ = \
        build_neighbor_data_numba_with_shifts(charges, coords, cell, pbc, cutoff_r)
    return idx_j, nbr_pos, disp_vec, dist, pair_offsets
