"""
O(1)-species periodic and molecular extensions for p-cMBDF:

  1. Multi-channel chemical weighting (+80-D):
     2-body radial functionals weighted by geometric-mean electronegativity
     sqrt(chi_i * chi_j), signed polar difference (chi_j - chi_i), and
     geometric-mean valence electron count sqrt(v_i * v_j), plus 3-body angular
     functionals weighted by (chi_i * chi_j * chi_k)^(1/3).
  2. Smooth Steinhardt crystal-field invariants (+36-D):
     Orthonormal complex spherical harmonics Y_{lm} (l = 2, 3, 4, 6) evaluated
     via the exact normalized associated Legendre recurrence, yielding
     rotationally invariant power spectra Q_2, Q_3, Q_4, Q_6 and 4-body
     bispectrum invariants W_2, W_4 (exact Wigner 3j symbols) across two radial
     shells and three O(1) chemical weightings (1, Z_j, chi_j - chi_i).
  3. Fixed 1-step 2-hop neighborhood pooling (+D):
     Smooth cutoff-weighted average of neighboring atoms' feature vectors,
     extending the local receptive field without learned message-passing weights.

All blocks are strictly O(1) in chemical species count, SO(3)-invariant,
permutation-invariant, and supercell-invariant to machine precision (~1e-14).
"""

import math
import numpy as np
import numba as nb


# Periodic-table valence electron counts (Z = 0..100)
valence_electrons = np.array([
    1.0,  # 0 ghost
    1, 2,                                                 # 1-2   H, He
    1, 2, 3, 4, 5, 6, 7, 8,                               # 3-10  Li..Ne
    1, 2, 3, 4, 5, 6, 7, 8,                               # 11-18 Na..Ar
    1, 2,                                                 # 19-20 K, Ca
    3, 4, 5, 6, 7, 8, 9, 10, 11, 12,                      # 21-30 Sc..Zn
    3, 4, 5, 6, 7, 8,                                     # 31-36 Ga..Kr
    1, 2,                                                 # 37-38 Rb, Sr
    3, 4, 5, 6, 7, 8, 9, 10, 11, 12,                      # 39-48 Y..Cd
    3, 4, 5, 6, 7, 8,                                     # 49-54 In..Xe
    1, 2,                                                 # 55-56 Cs, Ba
    3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 3,   # 57-71 La..Lu
    4, 5, 6, 7, 8, 9, 10, 11, 12,                         # 72-80 Hf..Hg
    3, 4, 5, 6, 7, 8,                                     # 81-86 Tl..Rn
    1, 2,                                                 # 87-88 Fr, Ra
    3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,              # 89-100 Ac..Fm
], dtype=np.float64)


@nb.jit(nopython=True)
def _interp_1d(grid, pos):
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


def _wigner3j_lll(l, m1, m2, m3):
    """Exact Wigner 3j symbol (l l l; m1 m2 m3) for integer l via Racah's formula."""
    if m1 + m2 + m3 != 0 or abs(m1) > l or abs(m2) > l or abs(m3) > l:
        return 0.0
    fac = math.factorial
    tri = (fac(l) ** 3) / fac(3 * l + 1)
    pref = math.sqrt(
        tri
        * fac(l + m1) * fac(l - m1)
        * fac(l + m2) * fac(l - m2)
        * fac(l + m3) * fac(l - m3)
    )
    t_min = max(0, -m1, m2)
    t_max = min(l, l - m1, l + m2)
    s = 0.0
    for t in range(t_min, t_max + 1):
        denom = (
            fac(t)
            * fac(t + m1)
            * fac(t - m2)
            * fac(l - t)
            * fac(l - m1 - t)
            * fac(l + m2 - t)
        )
        s += ((-1) ** t) / denom
    phase = (-1) ** m3
    return phase * pref * s


def _build_w3j_table(l):
    """Packed (m1_idx, m2_idx, m3_idx, val) arrays for non-zero Wigner 3j(l, l, l)."""
    m1_list, m2_list, m3_list, v_list = [], [], [], []
    for m1 in range(-l, l + 1):
        for m2 in range(-l, l + 1):
            m3 = -(m1 + m2)
            if abs(m3) <= l:
                val = _wigner3j_lll(l, m1, m2, m3)
                if abs(val) > 1e-15:
                    m1_list.append(m1 + l)
                    m2_list.append(m2 + l)
                    m3_list.append(m3 + l)
                    v_list.append(val)
    return (
        np.array(m1_list, dtype=np.int64),
        np.array(m2_list, dtype=np.int64),
        np.array(m3_list, dtype=np.int64),
        np.array(v_list, dtype=np.float64),
    )


W3J_L2_M1, W3J_L2_M2, W3J_L2_M3, W3J_L2_V = _build_w3j_table(2)
W3J_L4_M1, W3J_L4_M2, W3J_L4_M3, W3J_L4_V = _build_w3j_table(4)


@nb.jit(nopython=True)
def generate_multichem_features(charges, chis, vals, elem_indices,
                                neighbor_j, neighbor_pos, neighbor_dist, pair_offsets,
                                rconvs_arr, aconvs, cutoff_r, n_atm):
    """
    Compute 80-D multi-channel chemical p-cMBDF features:
      [0:20]  2-body radial weighted by sqrt(chi_i * chi_j)
      [20:40] 2-body polar radial weighted by (chi_j - chi_i)
      [40:60] 2-body radial weighted by sqrt(v_i * v_j)
      [60:80] 3-body angular weighted by (chi_i * chi_j * chi_k)^(1/3)
    """
    n_atoms = len(charges)
    m = rconvs_arr.shape[1]
    n_r = rconvs_arr.shape[2]
    size_r = rconvs_arr.shape[3]
    n_a = aconvs.shape[1]
    size_a = aconvs.shape[2]

    r_dim = m * n_r
    a_dim = m * n_a
    out = np.zeros((n_atoms, 3 * r_dim + a_dim), dtype=np.float64)

    r_scale = float(size_r) / cutoff_r
    a_scale = float(size_a) / np.pi
    inv_rcut = np.pi / cutoff_r

    for i in range(n_atoms):
        e_i = elem_indices[i]
        chi_i = chis[i]
        val_i = vals[i]
        start = pair_offsets[i]
        end = pair_offsets[i + 1]
        n_nbr = end - start

        for p in range(start, end):
            rij = neighbor_dist[p]
            if rij <= 1e-10 or rij >= cutoff_r:
                continue
            j = neighbor_j[p]
            fc = 0.5 * (np.cos(rij * inv_rcut) + 1.0)
            w_chi = np.sqrt(chi_i * chis[j]) * fc
            w_dchi = (chis[j] - chi_i) * fc
            w_val = np.sqrt(val_i * vals[j]) * fc

            pos_r = rij * r_scale
            col = 0
            for mi in range(m):
                for ri in range(n_r):
                    cv = _interp_1d(rconvs_arr[e_i, mi, ri], pos_r)
                    out[i, col] += w_chi * cv
                    out[i, r_dim + col] += w_dchi * cv
                    out[i, 2 * r_dim + col] += w_val * cv
                    col += 1

        base_a = 3 * r_dim
        for p1 in range(n_nbr):
            idx1 = start + p1
            rij = neighbor_dist[idx1]
            if rij <= 1e-10 or rij >= cutoff_r:
                continue
            j = neighbor_j[idx1]
            fc_ij = 0.5 * (np.cos(rij * inv_rcut) + 1.0)
            px_j = neighbor_pos[idx1, 0]
            py_j = neighbor_pos[idx1, 1]
            pz_j = neighbor_pos[idx1, 2]

            for p2 in range(p1 + 1, n_nbr):
                idx2 = start + p2
                rik = neighbor_dist[idx2]
                if rik <= 1e-10 or rik >= cutoff_r:
                    continue
                k = neighbor_j[idx2]
                dx_jk = neighbor_pos[idx2, 0] - px_j
                dy_jk = neighbor_pos[idx2, 1] - py_j
                dz_jk = neighbor_pos[idx2, 2] - pz_j
                rjk = np.sqrt(dx_jk * dx_jk + dy_jk * dy_jk + dz_jk * dz_jk)
                if rjk <= 1e-10 or rjk >= cutoff_r:
                    continue
                fc_ik = 0.5 * (np.cos(rik * inv_rcut) + 1.0)
                fc_jk = 0.5 * (np.cos(rjk * inv_rcut) + 1.0)

                cos_i = (rij * rij + rik * rik - rjk * rjk) / (2.0 * rij * rik)
                if cos_i > 1.0:
                    cos_i = 1.0
                elif cos_i < -1.0:
                    cos_i = -1.0
                sin_i = np.sqrt(max(0.0, 1.0 - cos_i * cos_i))
                theta_i = np.arctan2(sin_i, cos_i)

                cos_j = (rij * rij + rjk * rjk - rik * rik) / (2.0 * rij * rjk)
                cos_k = (rik * rik + rjk * rjk - rij * rij) / (2.0 * rik * rjk)

                w_base = (
                    2.0
                    * ((chi_i * chis[j] * chis[k]) ** (1.0 / 3.0))
                    * fc_ij * fc_ik * fc_jk
                    / ((rij * rik * rjk) ** n_atm)
                )
                atm_fac = cos_j * cos_k

                pos_a = theta_i * a_scale
                col = 0
                for mi in range(m):
                    for ai in range(n_a):
                        cv = _interp_1d(aconvs[mi, ai], pos_a)
                        if ai == 0:
                            out[i, base_a + col] += w_base * atm_fac * cv
                        else:
                            out[i, base_a + col] += w_base * cv
                        col += 1

    return out


@nb.jit(nopython=True)
def _eval_ylm_2346(ux, uy, uz, y2, y3, y4, y6):
    """Exact orthonormal complex spherical harmonics Y_{lm}(ux, uy, uz) for l = 2, 3, 4, 6."""
    z = uz
    if z > 1.0:
        z = 1.0
    elif z < -1.0:
        z = -1.0
    sin_t = np.sqrt(max(0.0, 1.0 - z * z))

    P = np.zeros((7, 7), dtype=np.float64)
    P[0, 0] = 0.5 / math.sqrt(np.pi)

    for m in range(1, 7):
        P[m, m] = -math.sqrt((2.0 * m + 1.0) / (2.0 * m)) * sin_t * P[m - 1, m - 1]
    for m in range(0, 6):
        P[m + 1, m] = math.sqrt(2.0 * m + 3.0) * z * P[m, m]
    for m in range(0, 5):
        for l in range(m + 2, 7):
            a = math.sqrt((4.0 * l * l - 1.0) / (l * l - m * m))
            b = math.sqrt(((l - 1.0) ** 2 - m * m) / (4.0 * (l - 1.0) ** 2 - 1.0))
            P[l, m] = a * (z * P[l - 1, m] - b * P[l - 2, m])

    if sin_t > 1e-14:
        e1 = complex(ux / sin_t, uy / sin_t)
    else:
        e1 = complex(1.0, 0.0)

    e_pow = np.empty(7, dtype=np.complex128)
    e_pow[0] = complex(1.0, 0.0)
    for m in range(1, 7):
        e_pow[m] = e_pow[m - 1] * e1

    y2[2] = complex(P[2, 0], 0.0)
    for m in range(1, 3):
        v = P[2, m] * e_pow[m]
        y2[2 + m] = v
        y2[2 - m] = (-1.0 if (m & 1) else 1.0) * np.conj(v)

    y3[3] = complex(P[3, 0], 0.0)
    for m in range(1, 4):
        v = P[3, m] * e_pow[m]
        y3[3 + m] = v
        y3[3 - m] = (-1.0 if (m & 1) else 1.0) * np.conj(v)

    y4[4] = complex(P[4, 0], 0.0)
    for m in range(1, 5):
        v = P[4, m] * e_pow[m]
        y4[4 + m] = v
        y4[4 - m] = (-1.0 if (m & 1) else 1.0) * np.conj(v)

    y6[6] = complex(P[6, 0], 0.0)
    for m in range(1, 7):
        v = P[6, m] * e_pow[m]
        y6[6 + m] = v
        y6[6 - m] = (-1.0 if (m & 1) else 1.0) * np.conj(v)


@nb.jit(nopython=True)
def generate_steinhardt_features(charges, chis, neighbor_j, neighbor_rij, neighbor_dist,
                                 pair_offsets, r_shells,
                                 w2_m1, w2_m2, w2_m3, w2_v,
                                 w4_m1, w4_m2, w4_m3, w4_v):
    """
    Compute 36-D smooth Steinhardt crystal-field invariants:
      2 shells x 3 weightings (1, Z_j, chi_j - chi_i)
      x 6 invariants (Q_2, Q_3, Q_4, Q_6, W_2, W_4).
    """
    n_atoms = len(charges)
    n_shells = len(r_shells)
    out = np.zeros((n_atoms, n_shells * 3 * 6), dtype=np.float64)

    y2 = np.zeros(5, dtype=np.complex128)
    y3 = np.zeros(7, dtype=np.complex128)
    y4 = np.zeros(9, dtype=np.complex128)
    y6 = np.zeros(13, dtype=np.complex128)

    q2 = np.zeros((3, 5), dtype=np.complex128)
    q3 = np.zeros((3, 7), dtype=np.complex128)
    q4 = np.zeros((3, 9), dtype=np.complex128)
    q6 = np.zeros((3, 13), dtype=np.complex128)
    wsum = np.zeros(3, dtype=np.float64)

    nw2 = len(w2_v)
    nw4 = len(w4_v)

    for i in range(n_atoms):
        start = pair_offsets[i]
        end = pair_offsets[i + 1]
        chi_i = chis[i]

        for s_idx in range(n_shells):
            rc = r_shells[s_idx]
            inv_rc = np.pi / rc
            q2[:] = 0.0
            q3[:] = 0.0
            q4[:] = 0.0
            q6[:] = 0.0
            wsum[:] = 0.0

            for p in range(start, end):
                rij = neighbor_dist[p]
                if rij <= 1e-10 or rij >= rc:
                    continue
                j = neighbor_j[p]
                fc = 0.5 * (np.cos(rij * inv_rc) + 1.0)
                ux = neighbor_rij[p, 0] / rij
                uy = neighbor_rij[p, 1] / rij
                uz = neighbor_rij[p, 2] / rij
                _eval_ylm_2346(ux, uy, uz, y2, y3, y4, y6)

                w0 = fc
                w1 = fc * charges[j]
                w2 = fc * (chis[j] - chi_i)

                wsum[0] += fc
                wsum[1] += fc * charges[j]
                wsum[2] += fc

                for k in range(5):
                    q2[0, k] += w0 * y2[k]
                    q2[1, k] += w1 * y2[k]
                    q2[2, k] += w2 * y2[k]
                for k in range(7):
                    q3[0, k] += w0 * y3[k]
                    q3[1, k] += w1 * y3[k]
                    q3[2, k] += w2 * y3[k]
                for k in range(9):
                    q4[0, k] += w0 * y4[k]
                    q4[1, k] += w1 * y4[k]
                    q4[2, k] += w2 * y4[k]
                for k in range(13):
                    q6[0, k] += w0 * y6[k]
                    q6[1, k] += w1 * y6[k]
                    q6[2, k] += w2 * y6[k]

            for ch in range(3):
                denom = wsum[ch]
                if denom <= 1e-12:
                    continue
                inv_d = 1.0 / denom
                n2 = 0.0
                for k in range(5):
                    q2[ch, k] *= inv_d
                    n2 += (q2[ch, k].real ** 2 + q2[ch, k].imag ** 2)
                n3 = 0.0
                for k in range(7):
                    q3[ch, k] *= inv_d
                    n3 += (q3[ch, k].real ** 2 + q3[ch, k].imag ** 2)
                n4 = 0.0
                for k in range(9):
                    q4[ch, k] *= inv_d
                    n4 += (q4[ch, k].real ** 2 + q4[ch, k].imag ** 2)
                n6 = 0.0
                for k in range(13):
                    q6[ch, k] *= inv_d
                    n6 += (q6[ch, k].real ** 2 + q6[ch, k].imag ** 2)

                Q2 = np.sqrt(4.0 * np.pi / 5.0 * n2)
                Q3 = np.sqrt(4.0 * np.pi / 7.0 * n3)
                Q4 = np.sqrt(4.0 * np.pi / 9.0 * n4)
                Q6 = np.sqrt(4.0 * np.pi / 13.0 * n6)

                W2 = 0.0
                if n2 > 1e-14:
                    acc2 = 0.0
                    for idx_w in range(nw2):
                        prod = q2[ch, w2_m1[idx_w]] * q2[ch, w2_m2[idx_w]] * q2[ch, w2_m3[idx_w]]
                        acc2 += w2_v[idx_w] * prod.real
                    W2 = acc2 / (n2 ** 1.5)

                W4 = 0.0
                if n4 > 1e-14:
                    acc4 = 0.0
                    for idx_w in range(nw4):
                        prod = q4[ch, w4_m1[idx_w]] * q4[ch, w4_m2[idx_w]] * q4[ch, w4_m3[idx_w]]
                        acc4 += w4_v[idx_w] * prod.real
                    W4 = acc4 / (n4 ** 1.5)

                base = (s_idx * 3 + ch) * 6
                out[i, base + 0] = Q2
                out[i, base + 1] = Q3
                out[i, base + 2] = Q4
                out[i, base + 3] = Q6
                out[i, base + 4] = W2
                out[i, base + 5] = W4

    return out


@nb.jit(nopython=True)
def generate_twohop_pooling(base_reps, neighbor_j, neighbor_dist, pair_offsets, r_hop):
    """
    Smooth cutoff-weighted 1-step neighborhood mean:
        P_i^(2hop) = sum_{j in N(i)} f_cut(R_ij; r_hop) * P_j / sum f_cut
    """
    n_atoms, F = base_reps.shape
    out = np.zeros((n_atoms, F), dtype=np.float64)
    inv_rc = np.pi / r_hop

    for i in range(n_atoms):
        start = pair_offsets[i]
        end = pair_offsets[i + 1]
        wsum = 0.0
        for p in range(start, end):
            rij = neighbor_dist[p]
            if rij <= 1e-10 or rij >= r_hop:
                continue
            j = neighbor_j[p]
            fc = 0.5 * (np.cos(rij * inv_rc) + 1.0)
            wsum += fc
            for f in range(F):
                out[i, f] += fc * base_reps[j, f]
        if wsum > 1e-12:
            inv_w = 1.0 / wsum
            for f in range(F):
                out[i, f] *= inv_w
    return out
