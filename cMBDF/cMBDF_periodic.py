"""
Periodic cMBDF: Extension to periodic / solid-state systems.

Extends cMBDF to handle periodic boundary conditions via neighbor lists.
Uses ASE for neighbor list construction (prototyping; Numba replacement later).
The representation generation is Numba-JIT compiled for speed.

Usage:
    from cMBDF_periodic import generate_mbdf_periodic

    # Bulk silicon (diamond cubic, 2 atoms)
    charges = np.array([14.0, 14.0])
    coords = np.array([[0, 0, 0], [1.3575, 1.3575, 1.3575]])
    cell = np.array([[5.43, 0, 0], [0, 5.43, 0], [0, 0, 5.43]])

    reps = generate_mbdf_periodic([charges], [coords], [cell],
                                   pbc=(True, True, True), rcut=6.0)
"""

import numpy as np
import numba as nb
from numpy import einsum
from scipy.signal import fftconvolve
from scipy.fft import next_fast_len
from ase import Atoms
from ase.neighborlist import neighbor_list


# Import convolution precomputation from cMBDF (identical for periodic)
from cMBDF import get_convolutions, fcut, hermite_polynomial


# Complete van der Waals radii (Angstrom) for Z=0..100
# Values from Alvarez (Dalton Trans. 2013, 42, 8617) / Bondi / Mantina et al.
# (Replaces legacy 1.0 A placeholders for d-block and f-block metals.)
rvdw = np.array((
    1.70,  # 0 Ghost
    1.20, 1.40, 1.82, 1.53, 1.92, 1.70, 1.55, 1.52, 1.47, 1.54,  # 1-10  H..Ne
    2.27, 1.73, 1.84, 2.10, 1.80, 1.80, 1.75, 1.88, 2.75, 2.31,  # 11-20 Na..Ca
    2.11, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 1.63, 1.40, 1.39,  # 21-30 Sc..Zn
    1.87, 2.11, 1.85, 1.90, 1.85, 2.02, 3.03, 2.49, 2.19, 2.16,  # 31-40 Ga..Zr
    2.07, 2.09, 2.09, 2.07, 1.95, 1.63, 1.72, 1.58, 1.93, 2.17,  # 41-50 Nb..Sn
    2.06, 2.06, 1.98, 2.16, 3.43, 2.68,                          # 51-56 Sb..Ba
    2.40, 2.35, 2.39, 2.29, 2.36, 2.29, 2.33, 2.37, 2.21, 2.29,  # 57-66 La..Dy
    2.16, 2.35, 2.27, 2.42, 2.21,                                # 67-71 Ho..Lu
    2.12, 2.17, 2.10, 2.05, 2.16, 2.02,                          # 72-77 Hf..Ir
    1.75, 1.66, 1.55, 1.96, 2.02, 2.07, 1.97, 2.02, 2.20,        # 78-86 Pt..Rn
    3.48, 2.83, 2.47, 2.45, 2.43, 2.41,                          # 87-92 Fr..U
    2.39, 2.43, 2.44, 2.45, 2.44, 2.45, 2.45, 2.45,              # 93-100 Np..Fm
), dtype=np.float64)

# Pauling electronegativities for Z=0..100 (noble gases / missing set to fallback)
pauling_en = np.array((
    1.00,  # 0 Ghost
    2.20, 1.00, 0.98, 1.57, 2.04, 2.55, 3.04, 3.44, 3.98, 1.00,  # 1-10
    0.93, 1.31, 1.61, 1.90, 2.19, 2.58, 3.16, 1.00, 0.82, 1.00,  # 11-20
    1.36, 1.54, 1.63, 1.66, 1.55, 1.83, 1.88, 1.91, 1.90, 1.65,  # 21-30
    1.81, 2.01, 2.18, 2.55, 2.96, 3.00, 0.82, 0.95, 1.22, 1.33,  # 31-40
    1.60, 2.16, 1.90, 2.20, 2.28, 2.20, 1.93, 1.69, 1.78, 1.96,  # 41-50
    2.05, 2.10, 2.66, 2.60, 0.79, 0.89,                          # 51-56
    1.10, 1.12, 1.13, 1.14, 1.13, 1.17, 1.20, 1.20, 1.20, 1.22,  # 57-66
    1.23, 1.24, 1.25, 1.10, 1.27,                                # 67-71
    1.30, 1.50, 2.36, 1.90, 2.20, 2.20,                          # 72-77
    2.28, 2.54, 2.00, 1.62, 2.33, 2.02, 2.00, 2.20, 2.20,        # 78-86
    0.70, 0.90, 1.10, 1.30, 1.50, 1.38,                          # 87-92
    1.36, 1.28, 1.30, 1.30, 1.30, 1.30, 1.30, 1.30,              # 93-100
), dtype=np.float64)


@nb.jit(nopython=True)
def _interp_1d_numba(grid, pos):
    """Linearly interpolate a 1D precomputed convolution grid at continuous index pos."""
    max_idx = grid.shape[0] - 1
    if pos <= 0.0:
        return grid[0]
    if pos >= max_idx:
        return grid[max_idx]
    fl = int(pos)
    ce = fl + 1
    if ce > max_idx:
        ce = max_idx
    frac = pos - fl
    return grid[fl] + frac * (grid[ce] - grid[fl])


def get_convolutions_element_specific(elems, rstep=0.0008, rcut=10.0,
                                       alpha_list=[1.5, 5.0], n_list=[3.0, 5.0],
                                       order=4, a1_ref=2.0, r_ref=1.70,
                                       a2=2.0, astep=0.0002, nAs=4):
    """
    Compute element-specific radial convolutions + universal angular convolutions.

    Each unique element gets its own radial convolution set with Gaussian width
    proportional to its van der Waals radius:
        sigma(Z) = sigma_0 * (r_vdW(Z) / r_ref),   a1(Z) = a1_ref * (r_ref / r_vdW(Z))^2
    so Carbon (r_vdW = 1.70 A) matches universal a1 = 2.0, smaller atoms have
    sharper Gaussians, and larger atoms have broader Gaussians. Hermite polynomials
    are evaluated on the dimensionless variable u = sqrt(a1) * r so each order m
    is the exact m-th derivative of the Gaussian kernel.

    Args:
        elems: array of unique atomic numbers present in the dataset

    Returns:
        (rconvs_arr, aconvs, elem_to_idx) where:
            rconvs_arr: (n_elems, m, n_weight, grid_size) radial convolutions
            aconvs: (m, nAs, grid_size) angular convolutions
            elem_to_idx: dict mapping Z -> index in rconvs_arr
    """
    step_r = rcut / next_fast_len(int(rcut / rstep))
    astep_actual = np.pi / next_fast_len(int(np.pi / astep))
    rgrid = np.arange(0.0, rcut, step_r)
    rgrid2 = np.arange(-rcut, rcut, step_r)
    agrid = np.arange(0.0, np.pi, astep_actual)
    agrid2 = np.arange(-np.pi, np.pi, astep_actual)

    size_r = len(rgrid)
    m = order + 1

    # Element-specific radial convolutions
    rconvs_list = []
    elem_to_idx = {}

    for idx, elem in enumerate(elems):
        z_int = int(elem)
        elem_to_idx[z_int] = idx
        rv = rvdw[z_int] if 0 <= z_int < len(rvdw) else r_ref
        # Larger vdW radius -> broader Gaussian -> smaller a1 = 1/(2*sigma^2)
        a1 = a1_ref * ((r_ref / rv) ** 2)
        sqrt_a1 = np.sqrt(a1)
        gaussian = np.exp(-a1 * (rgrid2 ** 2)) * np.sqrt(a1 / np.pi)

        # Exact derivatives of exp(-(sqrt(a1)*r)^2): H_k(sqrt(a1)*r) with a=1
        u_r = sqrt_a1 * rgrid2
        fms = [gaussian] + [
            gaussian * hermite_polynomial(u_r, i, 1.0) * (sqrt_a1 ** i)
            for i in range(1, m + 1)
        ]

        temp1, temp2 = [], []
        for i in range(m):
            fm = fms[i]
            temp_alpha = []
            for alpha in alpha_list:
                gn = np.exp(-alpha * rgrid)
                arr = fftconvolve(gn, fm, mode='same') * step_r
                max_val = np.max(np.abs(arr))
                if max_val > 0:
                    arr = arr / max_val
                temp_alpha.append(arr)
            temp1.append(np.array(temp_alpha))

            temp_n = []
            for n in n_list:
                gn = 2.2508 * ((rgrid + 1) ** n)
                arr = fftconvolve(1 / gn, fm, mode='same')[:size_r] * step_r
                max_val = np.max(np.abs(arr))
                if max_val > 0:
                    arr = arr / max_val
                temp_n.append(arr)
            temp2.append(np.array(temp_n))

        rconv = np.concatenate((np.asarray(temp1), np.asarray(temp2)), axis=1)
        rconvs_list.append(rconv)

    # Stack into (n_elems, m, n_weight, grid_size) array
    rconvs_arr = np.asarray(rconvs_list)

    # Universal angular convolutions (exact Gaussian derivatives in u = sqrt(a2)*theta)
    sqrt_a2 = np.sqrt(a2)
    gaussian_a = np.exp(-a2 * (agrid2 ** 2)) * np.sqrt(a2 / np.pi)
    u_a = sqrt_a2 * agrid2
    fms_a = [gaussian_a] + [
        gaussian_a * hermite_polynomial(u_a, i, 1.0) * (sqrt_a2 ** i)
        for i in range(1, m + 1)
    ]

    temp_ang = []
    for i in range(m):
        fm = fms_a[i]
        temp = []
        for n in range(1, nAs + 1):
            gn = np.cos(n * agrid)
            arr = fftconvolve(gn, fm, mode='same') * astep_actual
            max_val = np.max(np.abs(arr))
            if max_val > 0:
                arr = arr / max_val
            temp.append(arr)
        temp_ang.append(np.array(temp))

    aconvs = np.asarray(temp_ang)

    return rconvs_arr, aconvs, elem_to_idx


def build_neighbor_data(charges, coords, cell, pbc, cutoff_r, use_ase=False):
    """
    Build neighbor list for a periodic structure.

    Uses Numba-compiled neighbor list by default. Set use_ase=True
    for the ASE fallback (useful for debugging).

    Returns arrays suitable for Numba-compiled generate_data_periodic:
        neighbor_j:     (n_pairs,) int array — index of neighbor atom j
        neighbor_pos:   (n_pairs, 3) float array — position of j (with image shift)
        neighbor_rij:   (n_pairs, 3) float array — vector from i to j
        neighbor_dist:  (n_pairs,) float array — |r_ij|
        pair_offsets:   (n_atoms+1,) int array — neighbor_j[pair_offsets[i]:pair_offsets[i+1]]
                        gives the neighbors of atom i
    """
    n_atoms = len(charges)

    if not use_ase:
        # Use Numba-compiled neighbor list (faster, no ASE dependency)
        from neighbor_list_numba import build_neighbor_data_numba
        return build_neighbor_data_numba(charges, coords, cell, pbc, cutoff_r)

    # ASE fallback
    atoms = Atoms(
        numbers=charges.astype(int),
        positions=coords,
        cell=cell,
        pbc=pbc
    )

    idx_i, idx_j, dist_vec, dist = neighbor_list('ijDd', atoms, cutoff_r)

    sort_order = np.argsort(idx_i, kind='stable')
    idx_i = idx_i[sort_order]
    idx_j = idx_j[sort_order]
    dist_vec = dist_vec[sort_order]
    dist = dist[sort_order]

    neighbor_pos = coords[idx_i] + dist_vec

    pair_offsets = np.zeros(n_atoms + 1, dtype=np.int64)
    for i in range(n_atoms):
        pair_offsets[i + 1] = pair_offsets[i] + np.sum(idx_i == i)

    return (idx_j.astype(np.int64),
            neighbor_pos.astype(np.float64),
            dist_vec.astype(np.float64),
            dist.astype(np.float64),
            pair_offsets)


@nb.jit(nopython=True)
def generate_data_periodic(size, charges, coods,
                           nbr_j, nbr_pos, nbr_rij, nbr_dist, pair_offsets,
                           rconvs, aconvs, cutoff_r=6.0, n_atm=2.0):
    """
    Compute cMBDF features for a periodic structure using neighbor lists.

    Uses smooth cosine cutoff (mandatory for periodic systems) and linear
    interpolation on the precomputed convolution grids (eliminating bin-edge
    discontinuities and matching the differentiable PyTorch backend to machine
    precision).

    Args:
        size: number of atoms
        charges: (size,) nuclear charges
        coods: (size, 3) coordinates
        nbr_j: (n_pairs,) neighbor indices
        nbr_pos: (n_pairs, 3) neighbor positions (with image shifts)
        nbr_rij: (n_pairs, 3) displacement vectors i->j
        nbr_dist: (n_pairs,) distances
        pair_offsets: (size+1,) start/end indices per atom
        rconvs, aconvs: convolution grids (first element of tuple from get_convolutions)
        cutoff_r: radial cutoff
        n_atm: ATM damping exponent

    Returns:
        rep: (size, nrs + nAs) feature matrix
    """
    rconvs = rconvs[0]
    aconvs = aconvs[0]
    m1, n1 = rconvs.shape[0], rconvs.shape[1]
    m2, n2 = aconvs.shape[0], aconvs.shape[1]
    nrs = m1 * n1
    nAs = m2 * n2
    rstep = cutoff_r / rconvs.shape[-1]
    astep = np.pi / aconvs.shape[-1]

    rep_2b = np.zeros((size, nrs))
    rep_3b = np.zeros((size, nAs))

    for i in range(size):
        z_i = charges[i]
        start_i = pair_offsets[i]
        end_i = pair_offsets[i + 1]

        # --- 2-body: sum over neighbors of i ---
        for p in range(start_i, end_i):
            j = nbr_j[p]
            rij_norm = nbr_dist[p]

            if rij_norm > 0.0 and rij_norm < cutoff_r:
                z_j = charges[j]
                fcutij = 0.5 * (np.cos(np.pi * rij_norm / cutoff_r) + 1.0)
                pref = np.sqrt(z_i * z_j) * fcutij
                pos_r = rij_norm / rstep

                id2 = 0
                for i1 in range(m1):
                    for i2 in range(n1):
                        rep_2b[i, id2] += pref * _interp_1d_numba(rconvs[i1, i2], pos_r)
                        id2 += 1

        # --- 3-body: loop over pairs of neighbors (j, k) of i ---
        for p in range(start_i, end_i):
            rij_norm = nbr_dist[p]
            if rij_norm <= 0.0 or rij_norm >= cutoff_r:
                continue

            j = nbr_j[p]
            rij_vec = nbr_rij[p]
            z_j = charges[j]
            fcutij = 0.5 * (np.cos(np.pi * rij_norm / cutoff_r) + 1.0)

            for q in range(p + 1, end_i):
                rik_norm = nbr_dist[q]
                if rik_norm <= 0.0 or rik_norm >= cutoff_r:
                    continue

                k = nbr_j[q]
                rik_vec = nbr_rij[q]
                z_k = charges[k]
                fcutik = 0.5 * (np.cos(np.pi * rik_norm / cutoff_r) + 1.0)

                # R_jk: vector from neighbor j image to neighbor k image
                rkj_vec = nbr_pos[q] - nbr_pos[p]
                rkj_norm = np.sqrt(rkj_vec[0]**2 + rkj_vec[1]**2 + rkj_vec[2]**2)

                if rkj_norm < 1e-10 or rkj_norm >= cutoff_r:
                    continue

                fcutjk = 0.5 * (np.cos(np.pi * rkj_norm / cutoff_r) + 1.0)

                # Interior angles of triangle (i, j, k):
                # Use atan2(||rij x rik||, rij . rik) to avoid sqrt(eps) precision loss
                # of arccos near collinear angles (theta = 0, pi) in cubic crystals.
                dot_ij_ik = rij_vec[0]*rik_vec[0] + rij_vec[1]*rik_vec[1] + rij_vec[2]*rik_vec[2]
                cx = rij_vec[1]*rik_vec[2] - rij_vec[2]*rik_vec[1]
                cy = rij_vec[2]*rik_vec[0] - rij_vec[0]*rik_vec[2]
                cz = rij_vec[0]*rik_vec[1] - rij_vec[1]*rik_vec[0]
                ang1 = np.arctan2(np.sqrt(cx*cx + cy*cy + cz*cz), dot_ij_ik)

                # theta_j between (j->i = -rij_vec) and (j->k = rkj_vec)
                dot_ji_jk = -(rij_vec[0]*rkj_vec[0] + rij_vec[1]*rkj_vec[1] + rij_vec[2]*rkj_vec[2])
                cos2 = min(1.0, max(dot_ji_jk / (rij_norm * rkj_norm), -1.0))

                # theta_k between (k->j = -rkj_vec) and (k->i = -rik_vec)
                dot_kj_ki = rkj_vec[0]*rik_vec[0] + rkj_vec[1]*rik_vec[1] + rkj_vec[2]*rik_vec[2]
                cos3 = min(1.0, max(dot_kj_ki / (rkj_norm * rik_norm), -1.0))

                pos_a1 = ang1 / astep

                atm = (rij_norm * rik_norm * rkj_norm) ** n_atm
                charge_3b = (z_i * z_j * z_k) ** (1.0 / 3.0)
                pref = 2.0 * (charge_3b * fcutij * fcutik * fcutjk) / atm
                pref_atm = pref * cos2 * cos3

                id2 = 0
                for i1 in range(m2):
                    for i2 in range(n2):
                        v1 = _interp_1d_numba(aconvs[i1, i2], pos_a1)
                        if i2 == 0:
                            rep_3b[i, id2] += pref_atm * v1
                        else:
                            rep_3b[i, id2] += pref * v1
                        id2 += 1

    return np.hstack((rep_2b, rep_3b))


@nb.jit(nopython=True)
def generate_data_periodic_elemspec(size, charges, coods,
                                     nbr_j, nbr_pos, nbr_rij, nbr_dist, pair_offsets,
                                     rconvs_arr, aconvs, elem_indices,
                                     cutoff_r=6.0, n_atm=2.0):
    """
    Element-specific variant: uses per-element radial convolution grids with
    linear interpolation.

    rconvs_arr: (n_elems, m1, n1, grid_r) — one set per element
    elem_indices: (size,) int array — maps each atom to its element index in rconvs_arr
    """
    m1, n1 = rconvs_arr.shape[1], rconvs_arr.shape[2]
    m2, n2 = aconvs.shape[0], aconvs.shape[1]
    nrs = m1 * n1
    nAs = m2 * n2
    rstep = cutoff_r / rconvs_arr.shape[-1]
    astep = np.pi / aconvs.shape[-1]

    rep_2b = np.zeros((size, nrs))
    rep_3b = np.zeros((size, nAs))

    for i in range(size):
        z_i = charges[i]
        start_i = pair_offsets[i]
        end_i = pair_offsets[i + 1]

        # --- 2-body ---
        for p in range(start_i, end_i):
            j = nbr_j[p]
            rij_norm = nbr_dist[p]

            if rij_norm > 0.0 and rij_norm < cutoff_r:
                z_j = charges[j]
                fcutij = 0.5 * (np.cos(np.pi * rij_norm / cutoff_r) + 1.0)
                pref = np.sqrt(z_i * z_j) * fcutij
                pos_r = rij_norm / rstep

                # Use neighbor j's element-specific convolution
                j_elem_idx = elem_indices[j]

                id2 = 0
                for i1 in range(m1):
                    for i2 in range(n1):
                        rep_2b[i, id2] += pref * _interp_1d_numba(
                            rconvs_arr[j_elem_idx, i1, i2], pos_r)
                        id2 += 1

        # --- 3-body ---
        for p in range(start_i, end_i):
            rij_norm = nbr_dist[p]
            if rij_norm <= 0.0 or rij_norm >= cutoff_r:
                continue

            j = nbr_j[p]
            rij_vec = nbr_rij[p]
            z_j = charges[j]
            fcutij = 0.5 * (np.cos(np.pi * rij_norm / cutoff_r) + 1.0)

            for q in range(p + 1, end_i):
                rik_norm = nbr_dist[q]
                if rik_norm <= 0.0 or rik_norm >= cutoff_r:
                    continue

                k = nbr_j[q]
                rik_vec = nbr_rij[q]
                z_k = charges[k]
                fcutik = 0.5 * (np.cos(np.pi * rik_norm / cutoff_r) + 1.0)

                rkj_vec = nbr_pos[q] - nbr_pos[p]
                rkj_norm = np.sqrt(rkj_vec[0]**2 + rkj_vec[1]**2 + rkj_vec[2]**2)

                if rkj_norm < 1e-10 or rkj_norm >= cutoff_r:
                    continue

                fcutjk = 0.5 * (np.cos(np.pi * rkj_norm / cutoff_r) + 1.0)

                dot_ij_ik = rij_vec[0]*rik_vec[0] + rij_vec[1]*rik_vec[1] + rij_vec[2]*rik_vec[2]
                cx = rij_vec[1]*rik_vec[2] - rij_vec[2]*rik_vec[1]
                cy = rij_vec[2]*rik_vec[0] - rij_vec[0]*rik_vec[2]
                cz = rij_vec[0]*rik_vec[1] - rij_vec[1]*rik_vec[0]
                ang1 = np.arctan2(np.sqrt(cx*cx + cy*cy + cz*cz), dot_ij_ik)

                dot_ji_jk = -(rij_vec[0]*rkj_vec[0] + rij_vec[1]*rkj_vec[1] + rij_vec[2]*rkj_vec[2])
                cos2 = min(1.0, max(dot_ji_jk / (rij_norm * rkj_norm), -1.0))

                dot_kj_ki = rkj_vec[0]*rik_vec[0] + rkj_vec[1]*rik_vec[1] + rkj_vec[2]*rik_vec[2]
                cos3 = min(1.0, max(dot_kj_ki / (rkj_norm * rik_norm), -1.0))

                pos_a1 = ang1 / astep

                atm = (rij_norm * rik_norm * rkj_norm) ** n_atm
                charge_3b = (z_i * z_j * z_k) ** (1.0 / 3.0)
                pref = 2.0 * (charge_3b * fcutij * fcutik * fcutjk) / atm
                pref_atm = pref * cos2 * cos3

                id2 = 0
                for i1 in range(m2):
                    for i2 in range(n2):
                        v1 = _interp_1d_numba(aconvs[i1, i2], pos_a1)
                        if i2 == 0:
                            rep_3b[i, id2] += pref_atm * v1
                        else:
                            rep_3b[i, id2] += pref * v1
                        id2 += 1

    return np.hstack((rep_2b, rep_3b))


@nb.jit(nopython=True)
def generate_data_periodic_elemspec_multiscale(size, charges, coods,
                                               nbr_j, nbr_pos, nbr_rij, nbr_dist, pair_offsets,
                                               rconvs_arr, aconvs, elem_indices,
                                               n_atm_arr, cutoff_r=6.0):
    """
    Element-specific periodic cMBDF with multi-scale 3-body ATM radial damping.

    Computes standard 2-body features + one 3-body angular block per exponent in
    `n_atm_arr` (e.g. [1.0, 3.0] separates medium-range polyhedral coordination
    from short-range covalent bond angles) inside a single triplet pass.
    Dimensionality: nrs + len(n_atm_arr) * nAs — strictly O(1) in species count.
    """
    m1, n1 = rconvs_arr.shape[1], rconvs_arr.shape[2]
    m2, n2 = aconvs.shape[0], aconvs.shape[1]
    nrs = m1 * n1
    nAs = m2 * n2
    n_scales = len(n_atm_arr)
    rstep = cutoff_r / rconvs_arr.shape[-1]
    astep = np.pi / aconvs.shape[-1]

    rep_2b = np.zeros((size, nrs))
    rep_3b = np.zeros((size, n_scales * nAs))

    for i in range(size):
        z_i = charges[i]
        start_i = pair_offsets[i]
        end_i = pair_offsets[i + 1]

        # --- 2-body ---
        for p in range(start_i, end_i):
            j = nbr_j[p]
            rij_norm = nbr_dist[p]
            if rij_norm > 0.0 and rij_norm < cutoff_r:
                z_j = charges[j]
                fcutij = 0.5 * (np.cos(np.pi * rij_norm / cutoff_r) + 1.0)
                pref = np.sqrt(z_i * z_j) * fcutij
                pos_r = rij_norm / rstep
                j_elem_idx = elem_indices[j]

                id2 = 0
                for i1 in range(m1):
                    for i2 in range(n1):
                        rep_2b[i, id2] += pref * _interp_1d_numba(
                            rconvs_arr[j_elem_idx, i1, i2], pos_r)
                        id2 += 1

        # --- 3-body (multi-scale ATM in one pass) ---
        for p in range(start_i, end_i):
            rij_norm = nbr_dist[p]
            if rij_norm <= 0.0 or rij_norm >= cutoff_r:
                continue
            j = nbr_j[p]
            rij_vec = nbr_rij[p]
            z_j = charges[j]
            fcutij = 0.5 * (np.cos(np.pi * rij_norm / cutoff_r) + 1.0)

            for q in range(p + 1, end_i):
                rik_norm = nbr_dist[q]
                if rik_norm <= 0.0 or rik_norm >= cutoff_r:
                    continue
                k = nbr_j[q]
                rik_vec = nbr_rij[q]
                z_k = charges[k]
                fcutik = 0.5 * (np.cos(np.pi * rik_norm / cutoff_r) + 1.0)

                rkj_vec = nbr_pos[q] - nbr_pos[p]
                rkj_norm = np.sqrt(rkj_vec[0]**2 + rkj_vec[1]**2 + rkj_vec[2]**2)
                if rkj_norm < 1e-10 or rkj_norm >= cutoff_r:
                    continue

                fcutjk = 0.5 * (np.cos(np.pi * rkj_norm / cutoff_r) + 1.0)

                dot_ij_ik = rij_vec[0]*rik_vec[0] + rij_vec[1]*rik_vec[1] + rij_vec[2]*rik_vec[2]
                cx = rij_vec[1]*rik_vec[2] - rij_vec[2]*rik_vec[1]
                cy = rij_vec[2]*rik_vec[0] - rij_vec[0]*rik_vec[2]
                cz = rij_vec[0]*rik_vec[1] - rij_vec[1]*rik_vec[0]
                ang1 = np.arctan2(np.sqrt(cx*cx + cy*cy + cz*cz), dot_ij_ik)

                dot_ji_jk = -(rij_vec[0]*rkj_vec[0] + rij_vec[1]*rkj_vec[1] + rij_vec[2]*rkj_vec[2])
                cos2 = min(1.0, max(dot_ji_jk / (rij_norm * rkj_norm), -1.0))

                dot_kj_ki = rkj_vec[0]*rik_vec[0] + rkj_vec[1]*rik_vec[1] + rkj_vec[2]*rik_vec[2]
                cos3 = min(1.0, max(dot_kj_ki / (rkj_norm * rik_norm), -1.0))
                cos23 = cos2 * cos3

                pos_a1 = ang1 / astep
                r_prod = rij_norm * rik_norm * rkj_norm
                base_pref = 2.0 * ((z_i * z_j * z_k) ** (1.0 / 3.0)) * fcutij * fcutik * fcutjk

                id2 = 0
                for i1 in range(m2):
                    for i2 in range(n2):
                        v1 = _interp_1d_numba(aconvs[i1, i2], pos_a1)
                        val_base = base_pref * v1 * (cos23 if i2 == 0 else 1.0)
                        for s in range(n_scales):
                            rep_3b[i, s * nAs + id2] += val_base / (r_prod ** n_atm_arr[s])
                        id2 += 1

    return np.hstack((rep_2b, rep_3b))


@nb.jit(nopython=True)
def generate_ewald_kspace_features(size, charges, en_vals, coords, cell,
                                   etas, kcut=3.5):
    """
    Exact, supercell-invariant reciprocal-space (Ewald) 2-body features per atom.

    For each Gaussian screening width eta in `etas`, computes in O(N * N_k):
      - Nuclear-charge (Z) reciprocal Coulomb potential (minus self-term) & field norm |E_Z|
      - Charge-neutral electronegativity proxy (dchi_j = chi_j - mean(chi)) reciprocal
        Madelung potential, local ionic interaction energy dchi_i * phi_dchi(i), and
        electric field norm |E_dchi| (vanishes identically in pure elements & centrosymmetric sites)
      - Smooth reciprocal Gaussian atomic density (k^0 weight, minus self-term)

    Total features: 6 * len(etas) (default 3 etas -> 18 features), strictly O(1) in species.
    """
    n_eta = len(etas)
    out = np.zeros((size, 6 * n_eta))

    # Cell volume & reciprocal lattice B = 2*pi * (cell^-1)^T
    # Rows of cell are a1, a2, a3
    a1 = cell[0]
    a2 = cell[1]
    a3 = cell[2]

    c23 = np.array([
        a2[1]*a3[2] - a2[2]*a3[1],
        a2[2]*a3[0] - a2[0]*a3[2],
        a2[0]*a3[1] - a2[1]*a3[0],
    ])
    c31 = np.array([
        a3[1]*a1[2] - a3[2]*a1[1],
        a3[2]*a1[0] - a3[0]*a1[2],
        a3[0]*a1[1] - a3[1]*a1[0],
    ])
    c12 = np.array([
        a1[1]*a2[2] - a1[2]*a2[1],
        a1[2]*a2[0] - a1[0]*a2[2],
        a1[0]*a2[1] - a1[1]*a2[0],
    ])

    vol = abs(a1[0]*c23[0] + a1[1]*c23[1] + a1[2]*c23[2])
    if vol < 1e-8 or size == 0:
        return out

    # Reciprocal basis vectors b1, b2, b3 (signed volume to preserve orientation)
    signed_vol = a1[0]*c23[0] + a1[1]*c23[1] + a1[2]*c23[2]
    b1 = (2.0 * np.pi / signed_vol) * c23
    b2 = (2.0 * np.pi / signed_vol) * c31
    b3 = (2.0 * np.pi / signed_vol) * c12

    # Bound integer Miller indices (h, k, l) using cell lengths: |h| <= ceil(kcut * |a1| / (2*pi))
    a1_n = np.sqrt(a1[0]**2 + a1[1]**2 + a1[2]**2)
    a2_n = np.sqrt(a2[0]**2 + a2[1]**2 + a2[2]**2)
    a3_n = np.sqrt(a3[0]**2 + a3[1]**2 + a3[2]**2)

    hmax = int(np.ceil(kcut * a1_n / (2.0 * np.pi)))
    kmax = int(np.ceil(kcut * a2_n / (2.0 * np.pi)))
    lmax = int(np.ceil(kcut * a3_n / (2.0 * np.pi)))
    # Safety cap for extremely huge/vacuum cells
    hmax = min(hmax, 20)
    kmax = min(kmax, 20)
    lmax = min(lmax, 20)

    kcut2 = kcut * kcut
    four_pi_over_v = 4.0 * np.pi / vol
    inv_v = 1.0 / vol

    # Charge-neutral electronegativity proxy (supercell-invariant mean)
    en_mean = 0.0
    for i in range(size):
        en_mean += en_vals[i]
    en_mean /= size
    dchi = np.zeros(size)
    for i in range(size):
        dchi[i] = en_vals[i] - en_mean

    # Accumulators per atom and per eta
    phi_z = np.zeros((size, n_eta))
    e_z = np.zeros((size, n_eta, 3))
    phi_x = np.zeros((size, n_eta))
    e_x = np.zeros((size, n_eta, 3))
    rho_z = np.zeros((size, n_eta))

    cos_kr = np.zeros(size)
    sin_kr = np.zeros(size)

    # Loop over half-space of reciprocal lattice vectors (k and -k give identical real parts -> factor 2)
    for h in range(-hmax, hmax + 1):
        for k_idx in range(-kmax, kmax + 1):
            for l in range(-lmax, lmax + 1):
                # Canonical half-space: skip 0 and take only one of {k, -k}
                if h < 0:
                    continue
                if h == 0 and k_idx < 0:
                    continue
                if h == 0 and k_idx == 0 and l <= 0:
                    continue

                kx = h * b1[0] + k_idx * b2[0] + l * b3[0]
                ky = h * b1[1] + k_idx * b2[1] + l * b3[1]
                kz = h * b1[2] + k_idx * b2[2] + l * b3[2]
                k2 = kx*kx + ky*ky + kz*kz
                if k2 > kcut2 or k2 < 1e-12:
                    continue

                # Structure factors S_c, S_s for Z and dchi
                sc_z = 0.0
                ss_z = 0.0
                sc_x = 0.0
                ss_x = 0.0
                for i in range(size):
                    kr = kx * coords[i, 0] + ky * coords[i, 1] + kz * coords[i, 2]
                    c_i = np.cos(kr)
                    s_i = np.sin(kr)
                    cos_kr[i] = c_i
                    sin_kr[i] = s_i
                    zi = charges[i]
                    xi = dchi[i]
                    sc_z += zi * c_i
                    ss_z += zi * s_i
                    sc_x += xi * c_i
                    ss_x += xi * s_i

                inv_k2 = 1.0 / k2
                for e_idx in range(n_eta):
                    eta = etas[e_idx]
                    damp = np.exp(-k2 / (4.0 * eta * eta))
                    if damp < 1e-12:
                        continue
                    # Factor 2.0 accounts for +/- k pair
                    w_coul = 2.0 * four_pi_over_v * damp * inv_k2
                    w_dens = 2.0 * inv_v * damp

                    for i in range(size):
                        c_i = cos_kr[i]
                        s_i = sin_kr[i]
                        re_z = c_i * sc_z + s_i * ss_z
                        im_z = s_i * sc_z - c_i * ss_z
                        re_x = c_i * sc_x + s_i * ss_x
                        im_x = s_i * sc_x - c_i * ss_x

                        phi_z[i, e_idx] += w_coul * re_z
                        e_z[i, e_idx, 0] += w_coul * kx * im_z
                        e_z[i, e_idx, 1] += w_coul * ky * im_z
                        e_z[i, e_idx, 2] += w_coul * kz * im_z

                        phi_x[i, e_idx] += w_coul * re_x
                        e_x[i, e_idx, 0] += w_coul * kx * im_x
                        e_x[i, e_idx, 1] += w_coul * ky * im_x
                        e_x[i, e_idx, 2] += w_coul * kz * im_x

                        rho_z[i, e_idx] += w_dens * re_z

    # Subtract Ewald self-interaction terms and add k=0 term for smooth Gaussian density
    total_z = 0.0
    for i in range(size):
        total_z += charges[i]

    two_over_sqrt_pi = 2.0 / np.sqrt(np.pi)
    for e_idx in range(n_eta):
        eta = etas[e_idx]
        # Self-term for smooth Gaussian density: (eta / sqrt(pi))^3 * Z_i
        self_dens = (eta / np.sqrt(np.pi)) ** 3
        k0_dens = inv_v * total_z
        base = 6 * e_idx
        for i in range(size):
            zi = charges[i]
            xi = dchi[i]
            pz = phi_z[i, e_idx] - two_over_sqrt_pi * eta * zi
            px = phi_x[i, e_idx] - two_over_sqrt_pi * eta * xi
            ez_norm = np.sqrt(e_z[i, e_idx, 0]**2 + e_z[i, e_idx, 1]**2 + e_z[i, e_idx, 2]**2)
            ex_norm = np.sqrt(e_x[i, e_idx, 0]**2 + e_x[i, e_idx, 1]**2 + e_x[i, e_idx, 2]**2)
            rz = (rho_z[i, e_idx] + k0_dens) - self_dens * zi

            out[i, base + 0] = pz
            out[i, base + 1] = ez_norm
            out[i, base + 2] = px
            out[i, base + 3] = xi * px   # local Madelung ionic energy proxy
            out[i, base + 4] = ex_norm
            out[i, base + 5] = rz

    return out


@nb.jit(nopython=True)
def generate_data_periodic_en_2b(size, charges, en_vals,
                                 nbr_j, nbr_dist, pair_offsets,
                                 rconvs_2d, cutoff_r=6.0):
    """
    Optional O(1)-species Pauling electronegativity-weighted 2-body block.
    Uses geometric mean sqrt(chi_i * chi_j) and difference |chi_i - chi_j|
    for ionicity/covalency discrimination without increasing species scaling.

    rconvs_2d: (m1, n1, grid_r) radial convolutions (universal or averaged)
    Returns: (size, 2 * m1 * n1)
    """
    m1, n1 = rconvs_2d.shape[0], rconvs_2d.shape[1]
    nrs = m1 * n1
    rstep = cutoff_r / rconvs_2d.shape[-1]
    out = np.zeros((size, 2 * nrs))

    for i in range(size):
        chi_i = en_vals[i]
        start_i = pair_offsets[i]
        end_i = pair_offsets[i + 1]
        for p in range(start_i, end_i):
            j = nbr_j[p]
            rij_norm = nbr_dist[p]
            if rij_norm > 0.0 and rij_norm < cutoff_r:
                chi_j = en_vals[j]
                fcutij = 0.5 * (np.cos(np.pi * rij_norm / cutoff_r) + 1.0)
                pref_geom = np.sqrt(chi_i * chi_j) * fcutij
                pref_diff = abs(chi_i - chi_j) * fcutij
                pos_r = rij_norm / rstep

                id2 = 0
                for i1 in range(m1):
                    for i2 in range(n1):
                        v = _interp_1d_numba(rconvs_2d[i1, i2], pos_r)
                        out[i, id2] += pref_geom * v
                        out[i, nrs + id2] += pref_diff * v
                        id2 += 1

    return out


def get_cmbdf_periodic(charges, coords, cell, pbc, convs,
                       pad=None, rcut=6.0, n_atm=2.0,
                       elem_specific=False, elem_convs=None, elem_to_idx=None,
                       extra_chem_weights=False,
                       n_atm_list=None,
                       ewald_kspace=False,
                       ewald_etas=(0.15, 0.30, 0.45),
                       ewald_kcut=3.5,
                       multi_chem=False,
                       steinhardt=False,
                       steinhardt_shells=None,
                       two_hop=False,
                       r_hop=None):
    """
    Returns the local cMBDF representation for a periodic structure.

    Args:
        charges: (N,) nuclear charges
        coords: (N, 3) Cartesian coordinates
        cell: (3, 3) lattice vectors
        pbc: (3,) or bool — periodic boundary conditions
        convs: (rconvs, aconvs) from get_convolutions (universal mode)
        pad: zero-pad to this many atoms
        rcut: radial cutoff (default 6.0 for solids)
        n_atm: ATM damping exponent (used when n_atm_list is None)
        elem_specific: if True, use element-specific radial convolutions
        elem_convs: (rconvs_arr, aconvs) from get_convolutions_element_specific
        elem_to_idx: dict mapping Z -> index in rconvs_arr
        extra_chem_weights: if True, append O(1)-species electronegativity-weighted
                            2-body channels (geometric mean & difference)
        n_atm_list: optional sequence of ATM damping exponents (e.g. (1.0, 3.0))
                    for multi-scale coupled 3-body angular features
        ewald_kspace: if True, append O(1)-species reciprocal-space Ewald long-range
                      electrostatic & local-field features (6 * len(ewald_etas) dims)
        ewald_etas: Gaussian screening widths (1/Angstrom) for reciprocal Ewald block
        ewald_kcut: reciprocal-space cutoff (1/Angstrom)

    Returns:
        (pad, n_features) array
    """
    size = len(charges)
    if pad is None:
        pad = size

    # Build neighbor list
    nbr_j, nbr_pos, nbr_rij, nbr_dist, pair_offsets = build_neighbor_data(
        charges, coords, cell, pbc, rcut)

    if elem_specific and elem_convs is not None:
        rconvs_arr, aconvs = elem_convs
        elem_indices = np.array([elem_to_idx[int(z)] for z in charges], dtype=np.int64)
        if n_atm_list is not None:
            n_atm_arr = np.asarray(n_atm_list, dtype=np.float64)
            rep = generate_data_periodic_elemspec_multiscale(
                size, charges, coords, nbr_j, nbr_pos, nbr_rij, nbr_dist,
                pair_offsets, rconvs_arr, aconvs, elem_indices, n_atm_arr, rcut)
        else:
            rep = generate_data_periodic_elemspec(
                size, charges, coords, nbr_j, nbr_pos, nbr_rij, nbr_dist,
                pair_offsets, rconvs_arr, aconvs, elem_indices, rcut, n_atm)
        rconvs_for_en = rconvs_arr[0] if not isinstance(convs, tuple) else convs[0][0]
    else:
        rconvs, aconvs = convs
        if n_atm_list is not None:
            # Reuse multi-scale kernel with a 1-element broadcast for universal mode
            rconvs_arr = rconvs[0][None, ...]
            elem_indices = np.zeros(size, dtype=np.int64)
            n_atm_arr = np.asarray(n_atm_list, dtype=np.float64)
            rep = generate_data_periodic_elemspec_multiscale(
                size, charges, coords, nbr_j, nbr_pos, nbr_rij, nbr_dist,
                pair_offsets, rconvs_arr, aconvs[0], elem_indices, n_atm_arr, rcut)
        else:
            rep = generate_data_periodic(
                size, charges, coords, nbr_j, nbr_pos, nbr_rij, nbr_dist,
                pair_offsets, rconvs, aconvs, rcut, n_atm)
        rconvs_for_en = rconvs[0]

    extra_blocks = [rep]
    pbc_any = bool(pbc) if isinstance(pbc, bool) else any(pbc)
    if extra_chem_weights or ewald_kspace or multi_chem or steinhardt:
        en_vals = np.array([
            pauling_en[int(z)] if 0 <= int(z) < len(pauling_en) else 1.5
            for z in charges
        ], dtype=np.float64)

    if extra_chem_weights:
        rep_en = generate_data_periodic_en_2b(
            size, charges, en_vals, nbr_j, nbr_dist, pair_offsets,
            rconvs_for_en, rcut)
        extra_blocks.append(rep_en)

    if ewald_kspace:
        pbc_all = bool(pbc) if isinstance(pbc, bool) else all(pbc)
        etas_arr = np.asarray(ewald_etas, dtype=np.float64)
        if pbc_all:
            rep_ew = generate_ewald_kspace_features(
                size, charges, en_vals, coords, cell, etas_arr, float(ewald_kcut))
        else:
            rep_ew = np.zeros((size, 6 * len(etas_arr)), dtype=np.float64)
        extra_blocks.append(rep_ew)

    if multi_chem or steinhardt or two_hop:
        from cMBDF_upgrades import (
            valence_electrons,
            generate_multichem_features,
            generate_steinhardt_features,
            generate_twohop_pooling,
            W3J_L2_M1, W3J_L2_M2, W3J_L2_M3, W3J_L2_V,
            W3J_L4_M1, W3J_L4_M2, W3J_L4_M3, W3J_L4_V,
        )

    if multi_chem:
        val_vals = np.array([
            valence_electrons[int(z)] if 0 <= int(z) < len(valence_electrons) else 4.0
            for z in charges
        ], dtype=np.float64)
        if elem_specific and elem_convs is not None:
            mc_rconvs, mc_aconvs = elem_convs
            mc_eidx = elem_indices
        else:
            mc_rconvs = convs[0][0][None, ...]
            mc_aconvs = convs[1][0]
            mc_eidx = np.zeros(size, dtype=np.int64)
        rep_mc = generate_multichem_features(
            charges, en_vals, val_vals, mc_eidx,
            nbr_j, nbr_pos, nbr_dist, pair_offsets,
            mc_rconvs, mc_aconvs, rcut, n_atm)
        extra_blocks.append(rep_mc)

    if steinhardt:
        if steinhardt_shells is None:
            shells = (3.5, 6.0) if pbc_any else (2.2, 6.0)
        else:
            shells = steinhardt_shells
        rep_st = generate_steinhardt_features(
            charges, en_vals, nbr_j, nbr_rij, nbr_dist, pair_offsets,
            np.asarray(shells, dtype=np.float64),
            W3J_L2_M1, W3J_L2_M2, W3J_L2_M3, W3J_L2_V,
            W3J_L4_M1, W3J_L4_M2, W3J_L4_M3, W3J_L4_V)
        extra_blocks.append(rep_st)

    if len(extra_blocks) > 1:
        rep = np.hstack(extra_blocks)

    if two_hop:
        hop_cut = (4.5 if pbc_any else 3.5) if r_hop is None else float(r_hop)
        if hop_cut <= rcut:
            rep_hop = generate_twohop_pooling(rep, nbr_j, nbr_dist, pair_offsets, hop_cut)
        else:
            hj, _, _, hdist, hoff = build_neighbor_data(charges, coords, cell, pbc, hop_cut)
            rep_hop = generate_twohop_pooling(rep, hj, hdist, hoff, hop_cut)
        rep = np.hstack([rep, rep_hop])

    desc_size = rep.shape[1]

    # Zero-pad
    if pad > size:
        rep = np.vstack([rep, np.zeros((pad - size, desc_size))])

    return rep


def normalize_per_element(reps, nuclear_charges, mode='mean'):
    """
    Normalize cMBDF features per element across a dataset.

    For each element Z and each feature f, divides by the mean (or max)
    of that feature across all atoms of element Z in the training set.

    Args:
        reps: (n_structures, max_atoms, n_features) array
        nuclear_charges: list of arrays of nuclear charges
        mode: 'mean' or 'max'

    Returns:
        reps_norm: normalized array (same shape)
        norm_factors: dict mapping Z -> (n_features,) array of normalization factors
                      (save this for applying to test data)
    """
    n_feat = reps.shape[-1]

    # Collect per-element feature values
    elem_features = {}
    for i, charges in enumerate(nuclear_charges):
        n_atoms = len(charges)
        for a in range(n_atoms):
            z = int(charges[a])
            if z not in elem_features:
                elem_features[z] = []
            elem_features[z].append(reps[i, a, :])

    # Compute normalization factors
    norm_factors = {}
    for z, feats in elem_features.items():
        feats_arr = np.array(feats)
        if mode == 'mean':
            factors = np.mean(np.abs(feats_arr), axis=0)
        elif mode == 'max':
            factors = np.max(np.abs(feats_arr), axis=0)
        else:
            raise ValueError("mode must be 'mean' or 'max'")
        # Avoid division by zero or floating-point noise floor on identically-zero channels
        factors[factors < 1e-12] = 1.0
        norm_factors[z] = factors

    # Apply normalization
    reps_norm = reps.copy()
    for i, charges in enumerate(nuclear_charges):
        n_atoms = len(charges)
        for a in range(n_atoms):
            z = int(charges[a])
            reps_norm[i, a, :] = reps[i, a, :] / norm_factors[z]

    return reps_norm, norm_factors


def apply_normalization(reps, nuclear_charges, norm_factors):
    """
    Apply pre-computed normalization factors to new data.

    Args:
        reps: (n_structures, max_atoms, n_features) array
        nuclear_charges: list of arrays of nuclear charges
        norm_factors: dict from normalize_per_element

    Returns:
        reps_norm: normalized array
    """
    reps_norm = reps.copy()
    for i, charges in enumerate(nuclear_charges):
        n_atoms = len(charges)
        for a in range(n_atoms):
            z = int(charges[a])
            if z in norm_factors:
                reps_norm[i, a, :] = reps[i, a, :] / norm_factors[z]
    return reps_norm


from joblib import Parallel, delayed

def generate_mbdf_periodic(nuclear_charges, coords, cells, pbc=(True, True, True),
                           convs='None', alpha_list=[1.5, 5.0], n_list=[3.0, 5.0],
                           n_jobs=-1, a1=2.0, pad=None, rstep=0.0008,
                           rcut=6.0, astep=0.0002, nAs=4, order=4,
                           progress_bar=False, a2=2.0, n_atm=2.0,
                           elem_specific=False, extra_chem_weights=False,
                           n_atm_list=None, ewald_kspace=False,
                           ewald_etas=(0.15, 0.30, 0.45), ewald_kcut=3.5,
                           multi_chem=False, steinhardt=False,
                           steinhardt_shells=None, two_hop=False, r_hop=None):
    """
    Generate periodic cMBDF representations for a batch of structures.

    Args:
        nuclear_charges: list of arrays of nuclear charges
        coords: list of arrays of Cartesian coordinates
        cells: list of (3,3) arrays of lattice vectors
        pbc: tuple of 3 bools, or list of tuples (per structure)
        convs: precomputed convolutions (or 'None' to compute)
        rcut: radial cutoff (default 6.0 Å for solids)
        n_atm: ATM damping exponent (ignored if n_atm_list is set)
        elem_specific: use element-specific radial basis (vdW radii)
        extra_chem_weights: append electronegativity-weighted 2-body channels
        n_atm_list: optional list/tuple of ATM exponents (e.g. (1.0, 3.0))
        ewald_kspace: append reciprocal-space Ewald long-range 2-body features
        ewald_etas: screening widths for reciprocal-space Ewald block
        ewald_kcut: reciprocal-space cutoff (1/Angstrom)

    Returns:
        (n_structures, pad, n_features) array
    """
    lengths, charges = [], []

    for i in range(len(nuclear_charges)):
        q, r = nuclear_charges[i], coords[i]
        assert q.shape[0] == r.shape[0], \
            "charges and coordinates length mismatch at index %d" % i
        lengths.append(len(q))
        charges.append(q.astype(np.float64))

    if pad is None:
        pad = max(lengths)

    # Compute convolutions
    elem_convs = None
    elem_to_idx = None

    if elem_specific:
        all_elems = np.unique(np.concatenate(charges))
        rconvs_arr, aconvs_es, elem_to_idx = get_convolutions_element_specific(
            all_elems, rstep, rcut, alpha_list, n_list, order, a1_ref=a1,
            a2=a2, astep=astep, nAs=nAs)
        elem_convs = (rconvs_arr, aconvs_es)

    if type(convs) == str and (not elem_specific or extra_chem_weights):
        convs = get_convolutions(rstep, rcut, alpha_list, n_list, order,
                                 a1, a2, astep, nAs, gradients=False)

    # Handle pbc: single tuple for all, or per-structure
    if isinstance(pbc, (list, np.ndarray)) and len(pbc) == len(nuclear_charges):
        pbc_list = pbc
    else:
        pbc_list = [pbc] * len(nuclear_charges)

    coords_list = [np.asarray(r, dtype=np.float64) for r in coords]
    cells_list = [np.asarray(c, dtype=np.float64) for c in cells]

    if progress_bar:
        from tqdm import tqdm
        reps = Parallel(n_jobs=n_jobs)(
            delayed(get_cmbdf_periodic)(
                charge, cood, cell, pbc_i, convs, pad, rcut, n_atm,
                elem_specific, elem_convs, elem_to_idx, extra_chem_weights,
                n_atm_list, ewald_kspace, ewald_etas, ewald_kcut,
                multi_chem, steinhardt, steinhardt_shells, two_hop, r_hop)
            for charge, cood, cell, pbc_i in tqdm(
                list(zip(charges, coords_list, cells_list, pbc_list))))
    else:
        reps = Parallel(n_jobs=n_jobs)(
            delayed(get_cmbdf_periodic)(
                charge, cood, cell, pbc_i, convs, pad, rcut, n_atm,
                elem_specific, elem_convs, elem_to_idx, extra_chem_weights,
                n_atm_list, ewald_kspace, ewald_etas, ewald_kcut,
                multi_chem, steinhardt, steinhardt_shells, two_hop, r_hop)
            for charge, cood, cell, pbc_i in zip(
                charges, coords_list, cells_list, pbc_list))

    return np.asarray(reps)
