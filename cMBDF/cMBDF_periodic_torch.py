"""
Vectorized, differentiable periodic cMBDF in PyTorch.

Key capabilities:
1. Fast Numba-compiled neighbor lists returning integer image shifts (ASE fallback available)
2. Differentiable w.r.t. BOTH atomic coordinates (forces) AND lattice cell (virial/stress)
3. Fully vectorized across pairs, triplets, AND all convolution channels (single scatter_add_)
4. Supports both universal and element-specific (vdW-radius) radial convolutions
5. Supports CPU and GPU, per-structure and super-structure batched execution

Usage:
    from cMBDF_periodic_torch import generate_mbdf_periodic, compute_rep_periodic_differentiable
    reps = generate_mbdf_periodic(charges_list, coords_list, cells_list,
                                   pbc=(True, True, True), rcut=6.0, device='cuda')
"""

import numpy as np
import torch
from scipy.signal import fftconvolve
from scipy.fft import next_fast_len


def _hermite_np(x, degree, a=1.0):
    """Hermite polynomials for convolution precomputation (NumPy)."""
    if degree == 1:
        return -2 * a * x
    elif degree == 2:
        return 4 * (a * x) ** 2 - 2 * a
    elif degree == 3:
        return -8 * (a * x) ** 3 + 12 * a * x
    elif degree == 4:
        return 16 * (a * x) ** 4 - 48 * (a * x) ** 2 + 12 * a ** 2
    elif degree == 5:
        return -32 * (a * x) ** 5 + 160 * (a * x) ** 3 - 120 * (a * x)
    raise ValueError("Hermite degree must be in 1..5, got %d" % degree)


def get_convolutions(rstep=0.0008, rcut=6.0, alpha_list=[1.5, 5.0],
                     n_list=[3.0, 5.0], order=4, a1=2.0, a2=2.0,
                     astep=0.0002, nAs=4, device='cpu'):
    """Precompute universal convolution grids as torch tensors."""
    step_r = rcut / next_fast_len(int(rcut / rstep))
    astep_actual = np.pi / next_fast_len(int(np.pi / astep))
    rgrid = np.arange(0.0, rcut, step_r)
    rgrid2 = np.arange(-rcut, rcut, step_r)
    agrid = np.arange(0.0, np.pi, astep_actual)
    agrid2 = np.arange(-np.pi, np.pi, astep_actual)

    size_r = len(rgrid)
    gaussian_r = np.exp(-a1 * rgrid2**2) * np.sqrt(a1 / np.pi)
    m = order + 1

    fms = [gaussian_r] + [
        gaussian_r * _hermite_np(rgrid2, i, np.sqrt(a1)) * ((-np.sqrt(a1))**m)
        for i in range(1, m + 1)]

    temp1, temp2 = [], []
    for i in range(m):
        fm = fms[i]
        ta, tn = [], []
        for alpha in alpha_list:
            arr = fftconvolve(np.exp(-alpha * rgrid), fm, mode='same') * step_r
            ta.append(arr / np.max(np.abs(arr)))
        temp1.append(np.array(ta))
        for n in n_list:
            arr = fftconvolve(1 / (2.2508 * (rgrid + 1)**n), fm, mode='same')[:size_r] * step_r
            tn.append(arr / np.max(np.abs(arr)))
        temp2.append(np.array(tn))

    rconvs = torch.tensor(
        np.concatenate((np.asarray(temp1), np.asarray(temp2)), axis=1),
        dtype=torch.float64, device=device)

    gaussian_a = np.exp(-a2 * agrid2**2) * np.sqrt(a2 / np.pi)
    fms_a = [gaussian_a] + [
        gaussian_a * _hermite_np(agrid2, i, np.sqrt(a2)) * ((-np.sqrt(a2))**m)
        for i in range(1, m + 1)]

    temp_ang = []
    for i in range(m):
        fm = fms_a[i]
        temp = []
        for n in range(1, nAs + 1):
            arr = fftconvolve(np.cos(n * agrid), fm, mode='same') * astep_actual
            temp.append(arr / np.max(np.abs(arr)))
        temp_ang.append(np.array(temp))

    aconvs = torch.tensor(np.asarray(temp_ang), dtype=torch.float64, device=device)

    meta = {'rstep': step_r, 'astep': astep_actual, 'rcut': rcut}
    return rconvs, aconvs, meta


def get_convolutions_element_specific_torch(elems, rstep=0.0008, rcut=6.0,
                                            alpha_list=[1.5, 5.0], n_list=[3.0, 5.0],
                                            order=4, a1_ref=2.0, r_ref=1.70,
                                            a2=2.0, astep=0.0002, nAs=4, device='cpu'):
    """
    Precompute element-specific radial convolutions + universal angular convolutions
    as torch tensors, matching cMBDF_periodic.get_convolutions_element_specific exactly.
    """
    from cMBDF_periodic import get_convolutions_element_specific

    rconvs_np, aconvs_np, elem_to_idx = get_convolutions_element_specific(
        elems, rstep=rstep, rcut=rcut, alpha_list=alpha_list, n_list=n_list,
        order=order, a1_ref=a1_ref, r_ref=r_ref, a2=a2, astep=astep, nAs=nAs)

    step_r = rcut / rconvs_np.shape[-1]
    astep_actual = np.pi / aconvs_np.shape[-1]
    meta = {'rstep': step_r, 'astep': astep_actual, 'rcut': rcut}

    rconvs_t = torch.tensor(rconvs_np, dtype=torch.float64, device=device)
    aconvs_t = torch.tensor(aconvs_np, dtype=torch.float64, device=device)
    return rconvs_t, aconvs_t, elem_to_idx, meta


def _interp(grid, idx):
    """Differentiable linear interpolation into a 1D grid: grid (G,), idx (M,) -> (M,)."""
    max_idx = grid.shape[-1] - 1
    idx_c = idx.clamp(0.0, float(max_idx))
    fl = idx_c.long().clamp(0, max_idx)
    ce = (fl + 1).clamp(0, max_idx)
    f = idx_c - fl.to(idx.dtype)
    return grid[fl] + f * (grid[ce] - grid[fl])


def _interp_multi(grids, idx):
    """
    Differentiable vectorized linear interpolation across all channels at once.

    Args:
        grids: (C, G) tensor of C precomputed 1D curves
        idx:   (M,) continuous index tensor

    Returns:
        (M, C) interpolated values
    """
    max_idx = grids.shape[-1] - 1
    idx_c = idx.clamp(0.0, float(max_idx))
    fl = idx_c.long().clamp(0, max_idx)
    ce = (fl + 1).clamp(0, max_idx)
    f = (idx_c - fl.to(idx.dtype)).unsqueeze(1)  # (M, 1)
    # grids.T has shape (G, C); indexing by (M,) gives (M, C)
    gt = grids.transpose(0, 1)
    return gt[fl] + f * (gt[ce] - gt[fl])


def _interp_elemspec(grids, elem_idx, idx):
    """
    Differentiable vectorized linear interpolation for element-specific grids.

    Args:
        grids:    (n_elems, C, G) tensor
        elem_idx: (M,) long tensor — element index for each pair
        idx:      (M,) continuous grid index

    Returns:
        (M, C) interpolated values
    """
    max_idx = grids.shape[-1] - 1
    idx_c = idx.clamp(0.0, float(max_idx))
    fl = idx_c.long().clamp(0, max_idx)
    ce = (fl + 1).clamp(0, max_idx)
    f = (idx_c - fl.to(idx.dtype)).unsqueeze(1)  # (M, 1)
    # grids[elem_idx, :, fl] -> (M, C)
    v_fl = grids[elem_idx, :, fl]
    v_ce = grids[elem_idx, :, ce]
    return v_fl + f * (v_ce - v_fl)


def build_neighbor_data_torch(charges, coords, cell, pbc, cutoff,
                              device='cpu', use_ase=False, return_shifts=False):
    """
    Build periodic neighbor list and return torch tensors.

    Uses the fast Numba neighbor list by default (4.3x faster than ASE).
    Set return_shifts=True to also obtain integer image shifts S so that
    displacements can be reconstructed differentiably from (coords, cell).

    Returns:
        If return_shifts=False (backward compatible):
            (idx_i, idx_j, rij_vec, rij_dist, offsets, nbr_pos)
        If return_shifts=True:
            (idx_i, idx_j, rij_vec, rij_dist, offsets, nbr_pos, shifts)
    """
    coords_np = np.asarray(coords, dtype=np.float64)
    cell_np = np.asarray(cell, dtype=np.float64)
    charges_np = np.asarray(charges, dtype=np.float64)

    if not use_ase:
        from neighbor_list_numba import build_neighbor_data_numba_with_shifts
        ii, jj, nbr_pos, DD, dd, offsets, shifts = build_neighbor_data_numba_with_shifts(
            charges_np, coords_np, cell_np, pbc, cutoff)
    else:
        from ase import Atoms
        from ase.neighborlist import neighbor_list as ase_neighbor_list
        atoms = Atoms(numbers=charges_np.astype(int), positions=coords_np,
                      cell=cell_np, pbc=pbc)
        ii, jj, DD, dd, shifts = ase_neighbor_list('ijDdS', atoms, cutoff)
        order = np.argsort(ii, kind='stable')
        ii, jj, DD, dd, shifts = ii[order], jj[order], DD[order], dd[order], shifts[order]
        n_atoms = len(charges_np)
        offsets = np.zeros(n_atoms + 1, dtype=np.int64)
        if len(ii) > 0:
            np.cumsum(np.bincount(ii, minlength=n_atoms), out=offsets[1:])
        nbr_pos = coords_np[ii] + DD

    out = (
        torch.tensor(ii, dtype=torch.long, device=device),
        torch.tensor(jj, dtype=torch.long, device=device),
        torch.tensor(DD, dtype=torch.float64, device=device),
        torch.tensor(dd, dtype=torch.float64, device=device),
        torch.tensor(offsets, dtype=torch.long, device=device),
        torch.tensor(nbr_pos, dtype=torch.float64, device=device),
    )
    if return_shifts:
        return out + (torch.tensor(shifts, dtype=torch.float64, device=device),)
    return out


def _ewald_kspace_torch(charges_t, en_t, coords_t, cell_t, etas, kcut=3.5):
    """
    Differentiable reciprocal-space Ewald 2-body features (6 * len(etas) dims).
    Differentiates smoothly w.r.t. both `coords_t` (forces) and `cell_t` (stress).
    """
    device = coords_t.device
    dtype = coords_t.dtype
    N = coords_t.shape[0]
    n_eta = len(etas)

    signed_vol = torch.linalg.det(cell_t)
    vol = torch.abs(signed_vol)
    if float(vol.detach().item()) < 1e-8 or N == 0:
        zero = torch.zeros(N, 6 * n_eta, dtype=dtype, device=device)
        if coords_t.requires_grad or cell_t.requires_grad:
            zero = zero + 0.0 * coords_t.sum() + 0.0 * cell_t.sum()
        return zero

    # Reciprocal lattice vectors as rows: B = 2*pi * (cell^-1)^T
    B = (2.0 * torch.pi) * torch.linalg.inv(cell_t).T

    # Enumerate half-space Miller indices m = (h, k, l) with ||m B|| <= kcut
    cell_np = cell_t.detach().cpu().numpy()
    B_np = B.detach().cpu().numpy()
    h_max = int(np.ceil(kcut * np.linalg.norm(cell_np[0]) / (2.0 * np.pi))) + 1
    k_max = int(np.ceil(kcut * np.linalg.norm(cell_np[1]) / (2.0 * np.pi))) + 1
    l_max = int(np.ceil(kcut * np.linalg.norm(cell_np[2]) / (2.0 * np.pi))) + 1

    hs = np.arange(0, h_max + 1, dtype=np.int64)
    ks = np.arange(-k_max, k_max + 1, dtype=np.int64)
    ls = np.arange(-l_max, l_max + 1, dtype=np.int64)
    grid = np.stack(np.meshgrid(hs, ks, ls, indexing='ij'), axis=-1).reshape(-1, 3)
    half = (grid[:, 0] > 0) | ((grid[:, 0] == 0) & (grid[:, 1] > 0)) | (
        (grid[:, 0] == 0) & (grid[:, 1] == 0) & (grid[:, 2] > 0)
    )
    grid = grid[half]
    k_np = grid.astype(np.float64) @ B_np
    k2_np = np.sum(k_np * k_np, axis=1)
    keep = (k2_np > 0.0) & (k2_np <= kcut * kcut)
    m_t = torch.tensor(grid[keep], dtype=dtype, device=device)  # (M_k, 3)

    dchi_t = en_t - en_t.mean()
    inv_v = 1.0 / vol
    four_pi_over_v = (4.0 * torch.pi) * inv_v
    two_over_sqrt_pi = 2.0 / np.sqrt(np.pi)
    total_z = charges_t.sum()

    if m_t.shape[0] > 0:
        k_vecs = m_t @ B                                        # (M_k, 3)
        k2 = (k_vecs * k_vecs).sum(dim=1)                       # (M_k,)
        inv_k2 = 1.0 / k2
        kr = coords_t @ k_vecs.T                                # (N, M_k)
        cos_kr = torch.cos(kr)
        sin_kr = torch.sin(kr)

        sc_z = charges_t @ cos_kr                               # (M_k,)
        ss_z = charges_t @ sin_kr                               # (M_k,)
        sc_x = dchi_t @ cos_kr                                  # (M_k,)
        ss_x = dchi_t @ sin_kr                                  # (M_k,)

        re_z = cos_kr * sc_z.unsqueeze(0) + sin_kr * ss_z.unsqueeze(0)   # (N, M_k)
        im_z = sin_kr * sc_z.unsqueeze(0) - cos_kr * ss_z.unsqueeze(0)   # (N, M_k)
        re_x = cos_kr * sc_x.unsqueeze(0) + sin_kr * ss_x.unsqueeze(0)
        im_x = sin_kr * sc_x.unsqueeze(0) - cos_kr * ss_x.unsqueeze(0)

    blocks = []
    need_grad = coords_t.requires_grad or cell_t.requires_grad
    for eta in etas:
        eta_f = float(eta)
        if m_t.shape[0] > 0:
            damp = torch.exp(-k2 / (4.0 * eta_f * eta_f))
            # Match Numba's damp >= 1e-12 mask cleanly
            damp = torch.where(damp >= 1e-12, damp, torch.zeros_like(damp))
            w_coul = 2.0 * four_pi_over_v * damp * inv_k2       # (M_k,)
            w_dens = 2.0 * inv_v * damp                         # (M_k,)

            phi_z = (re_z * w_coul.unsqueeze(0)).sum(dim=1)
            phi_x = (re_x * w_coul.unsqueeze(0)).sum(dim=1)
            e_z = (im_z * w_coul.unsqueeze(0)) @ k_vecs         # (N, 3)
            e_x = (im_x * w_coul.unsqueeze(0)) @ k_vecs         # (N, 3)
            rho_z = (re_z * w_dens.unsqueeze(0)).sum(dim=1)
        else:
            phi_z = torch.zeros(N, dtype=dtype, device=device)
            phi_x = torch.zeros(N, dtype=dtype, device=device)
            e_z = torch.zeros(N, 3, dtype=dtype, device=device)
            e_x = torch.zeros(N, 3, dtype=dtype, device=device)
            rho_z = torch.zeros(N, dtype=dtype, device=device)

        pz = phi_z - two_over_sqrt_pi * eta_f * charges_t
        px = phi_x - two_over_sqrt_pi * eta_f * dchi_t
        ez2 = (e_z * e_z).sum(dim=1)
        ex2 = (e_x * e_x).sum(dim=1)
        if need_grad:
            ez_norm = torch.where(ez2 > 1e-28, torch.sqrt(ez2 + 1e-36), torch.zeros_like(ez2))
            ex_norm = torch.where(ex2 > 1e-28, torch.sqrt(ex2 + 1e-36), torch.zeros_like(ex2))
        else:
            ez_norm = torch.sqrt(ez2.clamp(min=0.0))
            ex_norm = torch.sqrt(ex2.clamp(min=0.0))
        self_dens = (eta_f / np.sqrt(np.pi)) ** 3
        rz = (rho_z + inv_v * total_z) - self_dens * charges_t

        blocks.append(torch.stack([pz, ez_norm, px, dchi_t * px, ex_norm, rz], dim=1))

    return torch.cat(blocks, dim=1)


def _eval_ylm_2346_torch(ux, uy, uz):
    """
    Singularity-free orthonormal complex spherical harmonics Y_{lm}(ux, uy, uz)
    for l = 2, 3, 4, 6 using the pole-free recurrence Q_l^m(z) = P_bar_l^m(z) / sin^m(theta),
    multiplied by (ux + i uy)^m so gradients are C^infinity everywhere including z = +/-1.

    Returns dict {l: (re_tensor, im_tensor)} each of shape (P, 2l+1) indexed as m + l.
    """
    P = ux.shape[0]
    dtype = ux.dtype
    device = ux.device
    z = uz

    # Q[(l, m)] tensors of shape (P,) for 0 <= m <= l <= 6
    Q = {}
    Q[(0, 0)] = torch.full((P,), 0.5 / np.sqrt(np.pi), dtype=dtype, device=device)
    for m in range(1, 7):
        Q[(m, m)] = -np.sqrt((2.0 * m + 1.0) / (2.0 * m)) * Q[(m - 1, m - 1)]
    for m in range(0, 6):
        Q[(m + 1, m)] = np.sqrt(2.0 * m + 3.0) * z * Q[(m, m)]
    for m in range(0, 5):
        for l in range(m + 2, 7):
            a = np.sqrt((4.0 * l * l - 1.0) / (l * l - m * m))
            b = np.sqrt(((l - 1.0) ** 2 - m * m) / (4.0 * (l - 1.0) ** 2 - 1.0))
            Q[(l, m)] = a * (z * Q[(l - 1, m)] - b * Q[(l - 2, m)])

    # Real and imaginary parts of (ux + i uy)^m for m = 0..6
    re_p = [torch.ones(P, dtype=dtype, device=device)]
    im_p = [torch.zeros(P, dtype=dtype, device=device)]
    for m in range(1, 7):
        re_p.append(re_p[-1] * ux - im_p[-1] * uy)
        im_p.append(re_p[-2] * uy + im_p[-1] * ux)

    out = {}
    for l in (2, 3, 4, 6):
        cols_re = [None] * (2 * l + 1)
        cols_im = [None] * (2 * l + 1)
        cols_re[l] = Q[(l, 0)]
        cols_im[l] = torch.zeros(P, dtype=dtype, device=device)
        for m in range(1, l + 1):
            qlm = Q[(l, m)]
            vre = qlm * re_p[m]
            vim = qlm * im_p[m]
            cols_re[l + m] = vre
            cols_im[l + m] = vim
            sgn = -1.0 if (m & 1) else 1.0
            cols_re[l - m] = sgn * vre
            cols_im[l - m] = -sgn * vim
        out[l] = (torch.stack(cols_re, dim=1), torch.stack(cols_im, dim=1))
    return out


def _steinhardt_torch(charges_t, en_t, idx_i, idx_j, rij_vec, rij_dist, N, r_shells):
    """
    Differentiable 36-D smooth Steinhardt crystal-field invariants:
      2 shells x 3 O(1) weightings (1, Z_j, chi_j - chi_i)
      x 6 invariants (Q_2, Q_3, Q_4, Q_6, W_2, W_4).
    """
    from cMBDF_upgrades import (
        W3J_L2_M1, W3J_L2_M2, W3J_L2_M3, W3J_L2_V,
        W3J_L4_M1, W3J_L4_M2, W3J_L4_M3, W3J_L4_V,
    )
    device = rij_vec.device
    dtype = rij_vec.dtype
    need_grad = rij_vec.requires_grad

    u = rij_vec / rij_dist.clamp(min=1e-12).unsqueeze(1)
    ylm = _eval_ylm_2346_torch(u[:, 0], u[:, 1], u[:, 2])

    w2_m1 = torch.tensor(W3J_L2_M1, dtype=torch.long, device=device)
    w2_m2 = torch.tensor(W3J_L2_M2, dtype=torch.long, device=device)
    w2_m3 = torch.tensor(W3J_L2_M3, dtype=torch.long, device=device)
    w2_v = torch.tensor(W3J_L2_V, dtype=dtype, device=device)
    w4_m1 = torch.tensor(W3J_L4_M1, dtype=torch.long, device=device)
    w4_m2 = torch.tensor(W3J_L4_M2, dtype=torch.long, device=device)
    w4_m3 = torch.tensor(W3J_L4_M3, dtype=torch.long, device=device)
    w4_v = torch.tensor(W3J_L4_V, dtype=dtype, device=device)

    zj = charges_t[idx_j]
    dchi_ij = en_t[idx_j] - en_t[idx_i]

    def _w_contract(q_re, q_im, m1, m2, m3, wv, n_l):
        # Real part of q[m1] * q[m2] * q[m3]
        a_r, a_i = q_re[:, m1], q_im[:, m1]
        b_r, b_i = q_re[:, m2], q_im[:, m2]
        c_r, c_i = q_re[:, m3], q_im[:, m3]
        ab_r = a_r * b_r - a_i * b_i
        ab_i = a_r * b_i + a_i * b_r
        abc_r = ab_r * c_r - ab_i * c_i
        acc = (abc_r * wv.unsqueeze(0)).sum(dim=1)
        safe_n = torch.where(n_l > 1e-14, n_l, torch.ones_like(n_l))
        return torch.where(n_l > 1e-14, acc / (safe_n ** 1.5), torch.zeros_like(n_l))

    shell_blocks = []
    for rc in r_shells:
        rc_f = float(rc)
        in_s = (rij_dist > 1e-10) & (rij_dist < rc_f)
        fc = torch.where(in_s, 0.5 * (torch.cos(torch.pi * rij_dist / rc_f) + 1.0), torch.zeros_like(rij_dist))

        weights = [fc, fc * zj, fc * dchi_ij]
        den_weights = [fc, fc * zj, fc]

        for ch in range(3):
            w_ch = weights[ch]
            den_w = den_weights[ch]
            wsum = torch.zeros(N, dtype=dtype, device=device)
            wsum.scatter_add_(0, idx_i, den_w)
            valid_a = wsum > 1e-12
            inv_d = torch.where(valid_a, 1.0 / torch.where(valid_a, wsum, torch.ones_like(wsum)), torch.zeros_like(wsum))

            q_norm = {}
            q_re_d, q_im_d = {}, {}
            for l in (2, 3, 4, 6):
                yre, yim = ylm[l]
                dim_l = 2 * l + 1
                qre = torch.zeros(N, dim_l, dtype=dtype, device=device)
                qim = torch.zeros(N, dim_l, dtype=dtype, device=device)
                idx_exp = idx_i.unsqueeze(1).expand(-1, dim_l)
                qre.scatter_add_(0, idx_exp, yre * w_ch.unsqueeze(1))
                qim.scatter_add_(0, idx_exp, yim * w_ch.unsqueeze(1))
                qre = qre * inv_d.unsqueeze(1)
                qim = qim * inv_d.unsqueeze(1)
                q_re_d[l], q_im_d[l] = qre, qim
                q_norm[l] = (qre * qre + qim * qim).sum(dim=1)

            def _ql(l):
                nl = q_norm[l]
                fac = 4.0 * np.pi / (2.0 * l + 1.0)
                if need_grad:
                    safe = torch.where(nl > 1e-28, nl, torch.ones_like(nl))
                    return torch.where(nl > 1e-28, torch.sqrt(fac * safe), torch.zeros_like(nl))
                return torch.sqrt((fac * nl).clamp(min=0.0))

            Q2 = _ql(2)
            Q3 = _ql(3)
            Q4 = _ql(4)
            Q6 = _ql(6)
            W2 = _w_contract(q_re_d[2], q_im_d[2], w2_m1, w2_m2, w2_m3, w2_v, q_norm[2])
            W4 = _w_contract(q_re_d[4], q_im_d[4], w4_m1, w4_m2, w4_m3, w4_v, q_norm[4])
            shell_blocks.append(torch.stack([Q2, Q3, Q4, Q6, W2, W4], dim=1))

    return torch.cat(shell_blocks, dim=1)


def _twohop_torch(rep, idx_i, idx_j, rij_dist, N, r_hop):
    """Differentiable fixed 1-step cutoff-weighted neighborhood average."""
    dtype = rep.dtype
    device = rep.device
    F = rep.shape[1]
    in_h = (rij_dist > 1e-10) & (rij_dist < r_hop)
    fc = torch.where(in_h, 0.5 * (torch.cos(torch.pi * rij_dist / r_hop) + 1.0), torch.zeros_like(rij_dist))
    num = torch.zeros(N, F, dtype=dtype, device=device)
    den = torch.zeros(N, dtype=dtype, device=device)
    num.scatter_add_(0, idx_i.unsqueeze(1).expand(-1, F), rep[idx_j] * fc.unsqueeze(1))
    den.scatter_add_(0, idx_i, fc)
    valid = den > 1e-12
    safe_den = torch.where(valid, den, torch.ones_like(den))
    return torch.where(valid.unsqueeze(1), num / safe_den.unsqueeze(1), torch.zeros_like(num))


def compute_rep_periodic_differentiable(charges_t, coords_t, cell_t, pbc,
                                        rconvs, aconvs, meta,
                                        rcut=6.0, n_atm=2.0,
                                        elem_specific=False, elem_indices_t=None,
                                        neighbor_data=None,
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
    Fully differentiable periodic cMBDF with respect to BOTH `coords_t` (forces)
    AND `cell_t` (virial / stress tensor), supporting the 40-D core and all
    extended O(1)-species blocks (multi-scale 3-body, reciprocal Ewald,
    multi-channel chemistry, Steinhardt Q_l/W_l, and fixed 1-step two-hop pooling).
    """
    device = coords_t.device
    dtype = coords_t.dtype
    N = coords_t.shape[0]
    pbc_any = bool(pbc) if isinstance(pbc, bool) else any(pbc)
    pbc_all = bool(pbc) if isinstance(pbc, bool) else all(pbc)

    if elem_specific:
        n_elems, m1, n1_w, grid_r = rconvs.shape
        nrs = m1 * n1_w
        rconvs_flat = rconvs.reshape(n_elems, nrs, grid_r)
    else:
        m1, n1_w, grid_r = rconvs.shape
        nrs = m1 * n1_w
        rconvs_flat = rconvs.reshape(nrs, grid_r)

    m2, n2_w, grid_a = aconvs.shape
    nAs = m2 * n2_w
    aconvs_flat = aconvs.reshape(nAs, grid_a)

    rstep = meta['rstep']
    astep = meta['astep']
    n_scales_3b = len(n_atm_list) if n_atm_list is not None else 1

    if neighbor_data is None:
        idx_i, idx_j, _, _, offsets, _, shifts = build_neighbor_data_torch(
            charges_t.detach().cpu().numpy(),
            coords_t.detach().cpu().numpy(),
            cell_t.detach().cpu().numpy(),
            pbc, rcut, device=device, return_shifts=True)
    else:
        idx_i, idx_j, offsets, shifts = neighbor_data

    # Chemical property tensors when needed
    en_t = None
    val_t = None
    if ewald_kspace or multi_chem or steinhardt:
        from cMBDF_periodic import pauling_en
        z_np = np.clip(np.round(charges_t.detach().cpu().numpy()).astype(np.int64), 0, len(pauling_en) - 1)
        en_t = torch.tensor(pauling_en[z_np], dtype=dtype, device=device)
    if multi_chem:
        from cMBDF_upgrades import valence_electrons
        z_np = np.clip(np.round(charges_t.detach().cpu().numpy()).astype(np.int64), 0, len(valence_electrons) - 1)
        val_t = torch.tensor(valence_electrons[z_np], dtype=dtype, device=device)

    n_pairs = idx_i.shape[0]
    if n_pairs == 0:
        rep_2b = torch.zeros(N, nrs, dtype=dtype, device=device)
        rep_3b = torch.zeros(N, n_scales_3b * nAs, dtype=dtype, device=device)
        rij_vec = torch.zeros(0, 3, dtype=dtype, device=device)
        rij_dist = torch.zeros(0, dtype=dtype, device=device)
        fcut_ij = torch.zeros(0, dtype=dtype, device=device)
        r_idx = torch.zeros(0, dtype=dtype, device=device)
        tri_i = torch.zeros(0, dtype=torch.long, device=device)
    else:
        shift_cart = shifts.to(dtype) @ cell_t                       # (n_pairs, 3)
        nbr_pos = coords_t[idx_j] + shift_cart                       # (n_pairs, 3)
        rij_vec = nbr_pos - coords_t[idx_i]                          # (n_pairs, 3)
        rij_dist = torch.linalg.norm(rij_vec, dim=1)                 # (n_pairs,)

        # ---- 2-body ----
        in_cut = rij_dist < rcut
        fcut_ij = torch.where(
            in_cut,
            0.5 * (torch.cos(torch.pi * rij_dist / rcut) + 1.0),
            torch.zeros_like(rij_dist))
        pref_2b = torch.sqrt(charges_t[idx_i] * charges_t[idx_j]) * fcut_ij
        r_idx = rij_dist / rstep

        if elem_specific:
            vals_2b = _interp_elemspec(rconvs_flat, elem_indices_t[idx_j], r_idx) * pref_2b.unsqueeze(1)
        else:
            vals_2b = _interp_multi(rconvs_flat, r_idx) * pref_2b.unsqueeze(1)

        rep_2b = torch.zeros(N, nrs, dtype=dtype, device=device)
        rep_2b.scatter_add_(0, idx_i.unsqueeze(1).expand(-1, nrs), vals_2b)

        # ---- 3-body ----
        offsets_np = offsets.detach().cpu().numpy()
        triplet_i_list, triplet_p_list, triplet_q_list = [], [], []
        for i in range(N):
            start = offsets_np[i]
            end = offsets_np[i + 1]
            n_neigh = end - start
            if n_neigh < 2:
                continue
            lp, lq = torch.triu_indices(n_neigh, n_neigh, offset=1, device=device)
            triplet_i_list.append(torch.full((lp.shape[0],), i, dtype=torch.long, device=device))
            triplet_p_list.append(lp + start)
            triplet_q_list.append(lq + start)

        if len(triplet_i_list) == 0:
            tri_i = torch.zeros(0, dtype=torch.long, device=device)
            rep_3b = torch.zeros(N, n_scales_3b * nAs, dtype=dtype, device=device)
        else:
            tri_i = torch.cat(triplet_i_list)
            tri_p = torch.cat(triplet_p_list)
            tri_q = torch.cat(triplet_q_list)

            rij_v = rij_vec[tri_p]
            rik_v = rij_vec[tri_q]
            rij_n = rij_dist[tri_p]
            rik_n = rij_dist[tri_q]

            rkj_v = nbr_pos[tri_q] - nbr_pos[tri_p]
            rkj_n = torch.linalg.norm(rkj_v, dim=1)

            valid = (rkj_n > 1e-10) & (rkj_n < rcut) & (rij_n < rcut) & (rik_n < rcut)
            if not valid.all():
                tri_i = tri_i[valid]
                tri_p = tri_p[valid]
                tri_q = tri_q[valid]
                rij_v = rij_v[valid]
                rik_v = rik_v[valid]
                rij_n = rij_n[valid]
                rik_n = rik_n[valid]
                rkj_v = rkj_v[valid]
                rkj_n = rkj_n[valid]

            if tri_i.shape[0] == 0:
                rep_3b = torch.zeros(N, n_scales_3b * nAs, dtype=dtype, device=device)
            else:
                j_idx = idx_j[tri_p]
                k_idx = idx_j[tri_q]

                fc_ij = 0.5 * (torch.cos(torch.pi * rij_n / rcut) + 1.0)
                fc_ik = 0.5 * (torch.cos(torch.pi * rik_n / rcut) + 1.0)
                fc_jk = 0.5 * (torch.cos(torch.pi * rkj_n / rcut) + 1.0)
                fc_tri = fc_ij * fc_ik * fc_jk
                r_prod = rij_n * rik_n * rkj_n

                dot_1 = (rij_v * rik_v).sum(dim=1)
                cross_1 = torch.cross(rij_v, rik_v, dim=1)
                if coords_t.requires_grad or cell_t.requires_grad:
                    cross_norm = torch.sqrt((cross_1 * cross_1).sum(dim=1) + 1e-30)
                else:
                    cross_norm = torch.linalg.norm(cross_1, dim=1)
                ang1 = torch.atan2(cross_norm, dot_1)

                cos2 = (-(rij_v * rkj_v).sum(dim=1) / (rij_n * rkj_n)).clamp(-1.0, 1.0)
                cos3 = ((rkj_v * rik_v).sum(dim=1) / (rkj_n * rik_n)).clamp(-1.0, 1.0)
                charge_3b = torch.pow(charges_t[tri_i] * charges_t[j_idx] * charges_t[k_idx], 1.0 / 3.0)

                a1_idx = ang1 / astep
                v1_all = _interp_multi(aconvs_flat, a1_idx)
                atm_mask = torch.arange(nAs, device=device) % n2_w == 0
                cos23 = (cos2 * cos3).unsqueeze(1)
                chan_mult = torch.where(atm_mask.unsqueeze(0), cos23, torch.ones_like(cos23))
                v1_weighted = v1_all * chan_mult

                exps = n_atm_list if n_atm_list is not None else (n_atm,)
                rep_3b_parts = []
                for exp_k in exps:
                    pref_k = 2.0 * charge_3b * fc_tri / (r_prod ** float(exp_k))
                    r3_k = torch.zeros(N, nAs, dtype=dtype, device=device)
                    r3_k.scatter_add_(0, tri_i.unsqueeze(1).expand(-1, nAs), v1_weighted * pref_k.unsqueeze(1))
                    rep_3b_parts.append(r3_k)
                rep_3b = torch.cat(rep_3b_parts, dim=1)

    blocks = [rep_2b, rep_3b]

    # ---- Optional reciprocal-space Ewald (+6 * len(ewald_etas)) ----
    if ewald_kspace:
        if pbc_all:
            rep_ew = _ewald_kspace_torch(charges_t, en_t, coords_t, cell_t, ewald_etas, float(ewald_kcut))
        else:
            rep_ew = torch.zeros(N, 6 * len(ewald_etas), dtype=dtype, device=device)
        blocks.append(rep_ew)

    # ---- Optional multi-channel chemical weighting (+80-D) ----
    if multi_chem:
        if n_pairs > 0:
            # Match Numba cMBDF_upgrades.generate_multichem_features: rconvs indexed by center atom i
            r_scale = float(grid_r) / float(rcut)
            r_idx_mc = rij_dist * r_scale
            if elem_specific:
                base_mc_r = _interp_elemspec(rconvs_flat, elem_indices_t[idx_i], r_idx_mc)
            else:
                base_mc_r = _interp_multi(rconvs_flat, r_idx_mc)

            w_chi = torch.sqrt(en_t[idx_i] * en_t[idx_j]) * fcut_ij
            w_dchi = (en_t[idx_j] - en_t[idx_i]) * fcut_ij
            w_val = torch.sqrt(val_t[idx_i] * val_t[idx_j]) * fcut_ij

            mc_r0 = torch.zeros(N, nrs, dtype=dtype, device=device)
            mc_r1 = torch.zeros(N, nrs, dtype=dtype, device=device)
            mc_r2 = torch.zeros(N, nrs, dtype=dtype, device=device)
            idx_e = idx_i.unsqueeze(1).expand(-1, nrs)
            mc_r0.scatter_add_(0, idx_e, base_mc_r * w_chi.unsqueeze(1))
            mc_r1.scatter_add_(0, idx_e, base_mc_r * w_dchi.unsqueeze(1))
            mc_r2.scatter_add_(0, idx_e, base_mc_r * w_val.unsqueeze(1))
        else:
            mc_r0 = torch.zeros(N, nrs, dtype=dtype, device=device)
            mc_r1 = torch.zeros(N, nrs, dtype=dtype, device=device)
            mc_r2 = torch.zeros(N, nrs, dtype=dtype, device=device)

        mc_a = torch.zeros(N, nAs, dtype=dtype, device=device)
        if tri_i.shape[0] > 0:
            a_scale = float(grid_a) / float(np.pi)
            v1_mc = _interp_multi(aconvs_flat, ang1 * a_scale) * chan_mult
            chi_3b = torch.pow(en_t[tri_i] * en_t[j_idx] * en_t[k_idx], 1.0 / 3.0)
            pref_mc_a = 2.0 * chi_3b * fc_tri / (r_prod ** float(n_atm))
            mc_a.scatter_add_(0, tri_i.unsqueeze(1).expand(-1, nAs), v1_mc * pref_mc_a.unsqueeze(1))

        blocks.extend([mc_r0, mc_r1, mc_r2, mc_a])

    # ---- Optional smooth Steinhardt Q_l / W_l (+36-D) ----
    if steinhardt:
        shells = ((3.5, 6.0) if pbc_any else (2.2, 6.0)) if steinhardt_shells is None else steinhardt_shells
        if n_pairs > 0:
            rep_st = _steinhardt_torch(charges_t, en_t, idx_i, idx_j, rij_vec, rij_dist, N, shells)
        else:
            rep_st = torch.zeros(N, len(shells) * 18, dtype=dtype, device=device)
        blocks.append(rep_st)

    rep = torch.cat(blocks, dim=1)

    # ---- Optional fixed 1-step two-hop pooling (+D) ----
    if two_hop:
        hop_cut = (4.5 if pbc_any else 3.5) if r_hop is None else float(r_hop)
        if n_pairs == 0:
            rep_hop = torch.zeros_like(rep)
        elif hop_cut <= rcut:
            rep_hop = _twohop_torch(rep, idx_i, idx_j, rij_dist, N, hop_cut)
        else:
            hi, hj, _, _, _, _, hsh = build_neighbor_data_torch(
                charges_t.detach().cpu().numpy(),
                coords_t.detach().cpu().numpy(),
                cell_t.detach().cpu().numpy(),
                pbc, hop_cut, device=device, return_shifts=True)
            h_vec = coords_t[hj] + hsh.to(dtype) @ cell_t - coords_t[hi]
            h_dist = torch.linalg.norm(h_vec, dim=1)
            rep_hop = _twohop_torch(rep, hi, hj, h_dist, N, hop_cut)
        rep = torch.cat([rep, rep_hop], dim=1)

    if n_pairs == 0 and (coords_t.requires_grad or cell_t.requires_grad):
        rep = rep + 0.0 * coords_t.sum() + 0.0 * cell_t.sum()

    return rep


def compute_rep_periodic(charges_np, coords_np, cell_np, pbc,
                         rconvs, aconvs, meta, rcut=6.0, n_atm=2.0,
                         elem_specific=False, elem_to_idx=None,
                         n_atm_list=None, ewald_kspace=False,
                         ewald_etas=(0.15, 0.30, 0.45), ewald_kcut=3.5,
                         multi_chem=False, steinhardt=False,
                         steinhardt_shells=None, two_hop=False, r_hop=None):
    """
    Compute periodic cMBDF for a single structure from NumPy arrays — fully vectorized.
    """
    device = rconvs.device
    dtype = rconvs.dtype
    charges_t = torch.tensor(charges_np, dtype=dtype, device=device)
    coords_t = torch.tensor(coords_np, dtype=dtype, device=device)
    cell_t = torch.tensor(cell_np, dtype=dtype, device=device)

    elem_indices_t = None
    if elem_specific:
        elem_indices_t = torch.tensor(
            [elem_to_idx[int(z)] for z in charges_np], dtype=torch.long, device=device)

    return compute_rep_periodic_differentiable(
        charges_t, coords_t, cell_t, pbc, rconvs, aconvs, meta,
        rcut=rcut, n_atm=n_atm,
        elem_specific=elem_specific, elem_indices_t=elem_indices_t,
        n_atm_list=n_atm_list, ewald_kspace=ewald_kspace,
        ewald_etas=ewald_etas, ewald_kcut=ewald_kcut,
        multi_chem=multi_chem, steinhardt=steinhardt,
        steinhardt_shells=steinhardt_shells, two_hop=two_hop, r_hop=r_hop)


def generate_mbdf_periodic_batched(nuclear_charges, coords, cells,
                                    pbc=(True, True, True), rcut=6.0, n_atm=2.0,
                                    device='cpu', rstep=0.0008, alpha_list=[1.5, 5.0],
                                    n_list=[3.0, 5.0], order=4, a1=2.0, a2=2.0,
                                    astep=0.0002, nAs=4, elem_specific=False):
    """
    Batched GPU/CPU processing: concatenate all structures into one super-structure,
    build a combined neighbor list with no cross-structure pairs, and run the
    vectorized computation once for all atoms.

    Returns list of (n_atoms_i, n_features) tensors (one per structure).
    """
    dtype = torch.float64
    charges_clean = [np.asarray(q, dtype=np.float64) for q in nuclear_charges]

    elem_to_idx = None
    if elem_specific:
        all_elems = np.unique(np.concatenate(charges_clean))
        rconvs, aconvs, elem_to_idx, meta = get_convolutions_element_specific_torch(
            all_elems, rstep=rstep, rcut=rcut, alpha_list=alpha_list, n_list=n_list,
            order=order, a1_ref=a1, a2=a2, astep=astep, nAs=nAs, device=device)
        n_elems, m1, n1_w, grid_r = rconvs.shape
        nrs = m1 * n1_w
        rconvs_flat = rconvs.reshape(n_elems, nrs, grid_r)
    else:
        rconvs, aconvs, meta = get_convolutions(
            rstep=rstep, rcut=rcut, alpha_list=alpha_list, n_list=n_list,
            order=order, a1=a1, a2=a2, astep=astep, nAs=nAs, device=device)
        m1, n1_w, grid_r = rconvs.shape
        nrs = m1 * n1_w
        rconvs_flat = rconvs.reshape(nrs, grid_r)

    m2, n2_w, grid_a = aconvs.shape
    nAs_total = m2 * n2_w
    aconvs_flat = aconvs.reshape(nAs_total, grid_a)
    rstep_val = meta['rstep']
    astep_val = meta['astep']

    if isinstance(pbc, (list, np.ndarray)) and len(pbc) == len(nuclear_charges) and isinstance(pbc[0], (list, tuple, np.ndarray)):
        pbc_list = pbc
    else:
        pbc_list = [pbc] * len(nuclear_charges)

    # === Step 1: Build all neighbor lists and concatenate ===
    all_idx_i = []
    all_idx_j = []
    all_rij_vec = []
    all_rij_dist = []
    all_nbr_pos = []
    all_charges_cat = []
    all_elem_idx_cat = []
    all_offsets = []
    atom_offset = 0
    pair_offset = 0
    struct_atom_ranges = []

    for q, r, c, p in zip(charges_clean, coords, cells, pbc_list):
        r = np.asarray(r, dtype=np.float64)
        c = np.asarray(c, dtype=np.float64)
        n_atoms = len(q)

        ii, jj, DD, dd, offsets, nbr_pos_s = build_neighbor_data_torch(
            q, r, c, p, rcut, 'cpu')

        all_idx_i.append(ii + atom_offset)
        all_idx_j.append(jj + atom_offset)
        all_rij_vec.append(DD)
        all_rij_dist.append(dd)
        all_nbr_pos.append(nbr_pos_s)
        all_charges_cat.append(torch.tensor(q, dtype=dtype))
        if elem_specific:
            all_elem_idx_cat.append(torch.tensor(
                [elem_to_idx[int(z)] for z in q], dtype=torch.long))

        shifted_offsets = offsets.clone() + pair_offset
        all_offsets.append((shifted_offsets, atom_offset, n_atoms))

        struct_atom_ranges.append((atom_offset, atom_offset + n_atoms))
        atom_offset += n_atoms
        pair_offset += len(ii)

    cat_idx_i = torch.cat(all_idx_i).to(device)
    cat_idx_j = torch.cat(all_idx_j).to(device)
    cat_rij_vec = torch.cat(all_rij_vec).to(device)
    cat_rij_dist = torch.cat(all_rij_dist).to(device)
    cat_nbr_pos = torch.cat(all_nbr_pos).to(device)
    cat_charges = torch.cat(all_charges_cat).to(device)
    cat_elem_idx = torch.cat(all_elem_idx_cat).to(device) if elem_specific else None
    N_total = atom_offset

    # === Step 2: 2-body (vectorized over ALL pairs and ALL channels) ===
    rep_2b = torch.zeros(N_total, nrs, dtype=dtype, device=device)
    if cat_idx_i.shape[0] > 0:
        fcut_ij = 0.5 * (torch.cos(torch.pi * cat_rij_dist / rcut) + 1.0)
        pref_2b = torch.sqrt(cat_charges[cat_idx_i] * cat_charges[cat_idx_j]) * fcut_ij
        r_idx = cat_rij_dist / rstep_val
        if elem_specific:
            vals_2b = _interp_elemspec(rconvs_flat, cat_elem_idx[cat_idx_j], r_idx) * pref_2b.unsqueeze(1)
        else:
            vals_2b = _interp_multi(rconvs_flat, r_idx) * pref_2b.unsqueeze(1)
        rep_2b.scatter_add_(0, cat_idx_i.unsqueeze(1).expand(-1, nrs), vals_2b)

    # === Step 3: 3-body (vectorized over ALL triplets and ALL channels) ===
    triplet_i_list, triplet_p_list, triplet_q_list = [], [], []
    for shifted_offsets, a_off, n_at in all_offsets:
        offsets_np = shifted_offsets.numpy()
        for i_local in range(n_at):
            i_global = i_local + a_off
            start = offsets_np[i_local]
            end = offsets_np[i_local + 1]
            n_neigh = end - start
            if n_neigh < 2:
                continue
            lp, lq = torch.triu_indices(n_neigh, n_neigh, offset=1)
            triplet_i_list.append(torch.full((lp.shape[0],), i_global, dtype=torch.long))
            triplet_p_list.append(lp + start)
            triplet_q_list.append(lq + start)

    rep_3b = torch.zeros(N_total, nAs_total, dtype=dtype, device=device)
    if len(triplet_i_list) > 0:
        tri_i = torch.cat(triplet_i_list).to(device)
        tri_p = torch.cat(triplet_p_list).to(device)
        tri_q = torch.cat(triplet_q_list).to(device)

        rij_v = cat_rij_vec[tri_p]
        rik_v = cat_rij_vec[tri_q]
        rij_n = cat_rij_dist[tri_p]
        rik_n = cat_rij_dist[tri_q]
        rkj_v = cat_nbr_pos[tri_q] - cat_nbr_pos[tri_p]
        rkj_n = torch.linalg.norm(rkj_v, dim=1)

        valid = (rkj_n > 1e-10) & (rkj_n < rcut)
        if not valid.all():
            tri_i, tri_p, tri_q = tri_i[valid], tri_p[valid], tri_q[valid]
            rij_v, rik_v = rij_v[valid], rik_v[valid]
            rij_n, rik_n, rkj_v, rkj_n = rij_n[valid], rik_n[valid], rkj_v[valid], rkj_n[valid]

        if tri_i.shape[0] > 0:
            j_idx = cat_idx_j[tri_p]
            k_idx = cat_idx_j[tri_q]

            fc_ij = 0.5 * (torch.cos(torch.pi * rij_n / rcut) + 1.0)
            fc_ik = 0.5 * (torch.cos(torch.pi * rik_n / rcut) + 1.0)
            fc_jk = 0.5 * (torch.cos(torch.pi * rkj_n / rcut) + 1.0)

            dot_1 = (rij_v * rik_v).sum(dim=1)
            cross_norm = torch.linalg.norm(torch.cross(rij_v, rik_v, dim=1), dim=1)
            ang1 = torch.atan2(cross_norm, dot_1)
            cos2 = (-(rij_v * rkj_v).sum(1) / (rij_n * rkj_n)).clamp(-1.0, 1.0)
            cos3 = ((rkj_v * rik_v).sum(1) / (rkj_n * rik_n)).clamp(-1.0, 1.0)
            atm = (rij_n * rik_n * rkj_n) ** n_atm
            charge_3b = torch.pow(cat_charges[tri_i] * cat_charges[j_idx] * cat_charges[k_idx], 1.0 / 3.0)
            pref_3b = 2.0 * (charge_3b * fc_ij * fc_ik * fc_jk) / atm

            v1_all = _interp_multi(aconvs_flat, ang1 / astep_val)
            atm_mask = torch.arange(nAs_total, device=device) % n2_w == 0
            cos23 = (cos2 * cos3).unsqueeze(1)
            chan_mult = torch.where(atm_mask.unsqueeze(0), cos23, torch.ones_like(cos23))
            vals_3b = v1_all * (pref_3b.unsqueeze(1) * chan_mult)
            rep_3b.scatter_add_(0, tri_i.unsqueeze(1).expand(-1, nAs_total), vals_3b)

    rep_full = torch.cat([rep_2b, rep_3b], dim=1)

    return [rep_full[start:end] for start, end in struct_atom_ranges]


def generate_mbdf_periodic(nuclear_charges, coords, cells,
                           pbc=(True, True, True), rcut=6.0, n_atm=2.0,
                           pad=None, device='cpu',
                           rstep=0.0008, alpha_list=[1.5, 5.0],
                           n_list=[3.0, 5.0], order=4, a1=2.0, a2=2.0,
                           astep=0.0002, nAs=4, elem_specific=False):
    """
    Generate periodic cMBDF representations for a batch of structures in PyTorch.

    Returns:
        (n_structures, pad, n_features) torch tensor
    """
    charges_clean = [np.asarray(q, dtype=np.float64) for q in nuclear_charges]
    elem_to_idx = None
    if elem_specific:
        all_elems = np.unique(np.concatenate(charges_clean))
        rconvs, aconvs, elem_to_idx, meta = get_convolutions_element_specific_torch(
            all_elems, rstep=rstep, rcut=rcut, alpha_list=alpha_list, n_list=n_list,
            order=order, a1_ref=a1, a2=a2, astep=astep, nAs=nAs, device=device)
    else:
        rconvs, aconvs, meta = get_convolutions(
            rstep=rstep, rcut=rcut, alpha_list=alpha_list, n_list=n_list,
            order=order, a1=a1, a2=a2, astep=astep, nAs=nAs, device=device)

    lengths = [len(q) for q in charges_clean]
    if pad is None:
        pad = max(lengths)

    if isinstance(pbc, (list, np.ndarray)) and len(pbc) == len(nuclear_charges) and isinstance(pbc[0], (list, tuple, np.ndarray)):
        pbc_list = pbc
    else:
        pbc_list = [pbc] * len(nuclear_charges)

    reps = []
    for q, r, c, p in zip(charges_clean, coords, cells, pbc_list):
        r = np.asarray(r, dtype=np.float64)
        c = np.asarray(c, dtype=np.float64)

        rep = compute_rep_periodic(
            q, r, c, p, rconvs, aconvs, meta, rcut, n_atm,
            elem_specific=elem_specific, elem_to_idx=elem_to_idx)

        N = len(q)
        if pad > N:
            padding = torch.zeros(pad - N, rep.shape[1], dtype=rep.dtype, device=rep.device)
            rep = torch.cat([rep, padding], dim=0)

        reps.append(rep)

    return torch.stack(reps, dim=0)
