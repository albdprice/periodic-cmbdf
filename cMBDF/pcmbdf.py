"""
p-cMBDF: Unified periodic convolutional Many-Body Distribution Functionals.

Unified API for generating periodic cMBDF representations with:
- Configurable body order: max_body = 3, 4, or 5
- Configurable backend: 'numba' (CPU, production) or 'torch' (GPU-accelerated)
- Element-specific radial basis option
- Per-element normalization

Usage:
    from pcmbdf import generate_pcmbdf

    # 3-body, Numba CPU (fastest for small structures)
    reps = generate_pcmbdf(charges, coords, cells, max_body=3, backend='numba')

    # 4-body, GPU (best for large structures or batches)
    reps = generate_pcmbdf(charges, coords, cells, max_body=4, backend='torch')

    # 5-body, toggleable
    reps = generate_pcmbdf(charges, coords, cells, max_body=5, backend='numba')

Feature dimensions:
    max_body=3: 40 features (20 radial + 20 angular)
    max_body=4: 60 features (40 + 20 solid angle)
    max_body=5: 72 features (40 + 20 solid angle + 12 OOP angle)
"""

import numpy as np


def generate_pcmbdf(nuclear_charges, coords, cells,
                     pbc=(True, True, True),
                     max_body=3, backend='numba',
                     preset=None,
                     rcut=6.0, n_atm=2.0, n_atm_4b=1.0,
                     elem_specific=True,
                     normalize=True, norm_mode='mean',
                     pad=None, n_jobs=-1, progress_bar=False,
                     device='cuda',
                     # Convolution hyperparameters
                     order=4, order_4b=4, n_dih=4,
                     order_5b=3, n_5b=3,
                     **conv_kwargs):
    """
    Generate p-cMBDF representations.

    Args:
        nuclear_charges: list of arrays of nuclear charges
        coords: list of arrays of Cartesian coordinates
        cells: list of (3,3) lattice vectors
        pbc: periodic boundary conditions
        max_body: 3 (40 dim), 4 (60 dim), or 5 (72 dim)
        backend: 'numba' (CPU) or 'torch' (GPU if available)
        preset: optional O(1)-species feature preset for Numba max_body=3:
                - None / 'core': 40-D core p-cMBDF
                - 'solid_compact': 78-D (multi-scale 3-body + reciprocal Ewald)
                - 'solid_full': 388-D (78-D + multi-channel chem + Steinhardt Ql/Wl + 2-hop)
                - 'molecule_extended': 156-D (40-D + multi-channel chem + Steinhardt Ql/Wl)
                - 'auto': 'solid_full' if periodic else 'molecule_extended'
        rcut: radial cutoff in Angstrom
        n_atm: ATM damping for 2+3 body
        n_atm_4b: ATM damping for 4+5 body
        elem_specific: use element-specific radial basis
        normalize: apply per-element normalization
        norm_mode: 'mean' or 'max'
        pad: zero-pad to this many atoms
        n_jobs: parallelism for Numba backend
        progress_bar: show tqdm progress
        device: 'cpu' or 'cuda' for torch backend

    Returns:
        reps: (n_structures, pad, n_features) array or tensor
        norm_factors: dict (if normalize=True) or None
    """
    if preset is not None:
        if preset == 'auto':
            pbc_any = bool(pbc) if isinstance(pbc, bool) else any(pbc)
            preset_eff = 'solid_full' if pbc_any else 'molecule_extended'
        else:
            preset_eff = preset

        if preset_eff == 'core':
            pass
        elif preset_eff == 'solid_compact':
            conv_kwargs.setdefault('n_atm_list', (1.0, 3.0))
            conv_kwargs.setdefault('ewald_kspace', True)
        elif preset_eff == 'solid_full':
            conv_kwargs.setdefault('n_atm_list', (1.0, 3.0))
            conv_kwargs.setdefault('ewald_kspace', True)
            conv_kwargs.setdefault('multi_chem', True)
            conv_kwargs.setdefault('steinhardt', True)
            conv_kwargs.setdefault('two_hop', True)
        elif preset_eff == 'molecule_extended':
            conv_kwargs.setdefault('multi_chem', True)
            conv_kwargs.setdefault('steinhardt', True)
        else:
            raise ValueError(
                "preset must be None, 'core', 'solid_compact', 'solid_full', "
                "'molecule_extended', or 'auto'"
            )

    if backend == 'numba':
        return _generate_numba(
            nuclear_charges, coords, cells, pbc, max_body,
            rcut, n_atm, n_atm_4b, elem_specific, normalize, norm_mode,
            pad, n_jobs, progress_bar,
            order, order_4b, n_dih, order_5b, n_5b, **conv_kwargs)
    elif backend == 'torch':
        return _generate_torch(
            nuclear_charges, coords, cells, pbc, max_body,
            rcut, n_atm, n_atm_4b, elem_specific, normalize, norm_mode,
            pad, device, progress_bar,
            order, order_4b, n_dih, order_5b, n_5b, **conv_kwargs)
    else:
        raise ValueError("backend must be 'numba' or 'torch'")


def _generate_numba(nuclear_charges, coords, cells, pbc, max_body,
                     rcut, n_atm, n_atm_4b, elem_specific, normalize, norm_mode,
                     pad, n_jobs, progress_bar,
                     order, order_4b, n_dih, order_5b, n_5b, **conv_kwargs):
    """Numba CPU backend."""
    if max_body == 3:
        from cMBDF_periodic import generate_mbdf_periodic
        reps = generate_mbdf_periodic(
            nuclear_charges, coords, cells, pbc=pbc,
            rcut=rcut, n_atm=n_atm, elem_specific=elem_specific,
            n_jobs=n_jobs, pad=pad, progress_bar=progress_bar,
            order=order, **conv_kwargs)
    else:
        from cMBDF_higher_body import generate_mbdf_periodic_higher
        reps = generate_mbdf_periodic_higher(
            nuclear_charges, coords, cells, pbc=pbc,
            rcut=rcut, n_atm=n_atm, n_atm_4b=n_atm_4b,
            max_body=max_body, elem_specific=elem_specific,
            order_4b=order_4b, n_dih=n_dih,
            order_5b=order_5b, n_5b=n_5b,
            n_jobs=n_jobs, pad=pad, progress_bar=progress_bar,
            order=order, **conv_kwargs)

    norm_factors = None
    if normalize:
        from cMBDF_periodic import normalize_per_element
        reps, norm_factors = normalize_per_element(reps, nuclear_charges, mode=norm_mode)

    return reps, norm_factors


def _generate_torch(nuclear_charges, coords, cells, pbc, max_body,
                     rcut, n_atm, n_atm_4b, elem_specific, normalize, norm_mode,
                     pad, device, progress_bar,
                     order, order_4b, n_dih, order_5b, n_5b, **conv_kwargs):
    """PyTorch GPU/CPU backend with vectorized 2/3/4/5-body & element-specific basis."""
    import torch
    from cMBDF_periodic_torch import (
        get_convolutions, get_convolutions_element_specific_torch,
        build_neighbor_data_torch, compute_rep_periodic, _interp_multi
    )

    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU", flush=True)
        device = 'cpu'

    charges_clean = [np.asarray(q, dtype=np.float64) for q in nuclear_charges]
    filtered_kwargs = {
        k: v for k, v in conv_kwargs.items()
        if k in ['rstep', 'alpha_list', 'n_list', 'a1', 'a2', 'astep', 'nAs']
    }

    # Precompute 2+3 body convolutions (element-specific or universal)
    elem_to_idx = None
    if elem_specific:
        all_elems = np.unique(np.concatenate(charges_clean))
        a1_val = filtered_kwargs.pop('a1', 2.0)
        rconvs, aconvs, elem_to_idx, meta = get_convolutions_element_specific_torch(
            all_elems, rcut=rcut, order=order, a1_ref=a1_val, device=device,
            **filtered_kwargs)
    else:
        rconvs, aconvs, meta = get_convolutions(
            rcut=rcut, order=order, device=device, **filtered_kwargs)

    dtype = torch.float64

    # 4-body convolutions
    dconvs_t = None
    n_4b = 0
    if max_body >= 4:
        from cMBDF_higher_body import get_dihedral_convolutions
        dconvs_np, _ = get_dihedral_convolutions(order=order_4b, n_dih=n_dih)
        dconvs_t = torch.tensor(dconvs_np, dtype=dtype, device=device)
        n_4b = dconvs_t.shape[0] * dconvs_t.shape[1]

    # 5-body convolutions
    fconvs_t = None
    n_5b_feat = 0
    if max_body >= 5:
        from cMBDF_higher_body import get_fivebody_convolutions
        fconvs_np, _ = get_fivebody_convolutions(order=order_5b, n_5b=n_5b)
        fconvs_t = torch.tensor(fconvs_np, dtype=dtype, device=device)
        n_5b_feat = fconvs_t.shape[0] * fconvs_t.shape[1]

    if isinstance(pbc, (list, np.ndarray)) and len(pbc) == len(nuclear_charges) and isinstance(pbc[0], (list, tuple, np.ndarray)):
        pbc_list = pbc
    else:
        pbc_list = [pbc] * len(nuclear_charges)

    lengths = [len(q) for q in charges_clean]
    pad_val = max(lengths) if pad is None else pad

    all_reps = []

    for struct_idx, (q_np, r, c, p) in enumerate(zip(charges_clean, coords, cells, pbc_list)):
        r_np = np.asarray(r, dtype=np.float64)
        c_np = np.asarray(c, dtype=np.float64)
        N = len(q_np)

        # ---- 2-body + 3-body (+ optional extended O(1) solid/molecular blocks) ----
        rep_23 = compute_rep_periodic(
            q_np, r_np, c_np, p, rconvs, aconvs, meta,
            rcut=rcut, n_atm=n_atm,
            elem_specific=elem_specific, elem_to_idx=elem_to_idx,
            n_atm_list=conv_kwargs.get('n_atm_list', None),
            ewald_kspace=conv_kwargs.get('ewald_kspace', False),
            ewald_etas=conv_kwargs.get('ewald_etas', (0.15, 0.30, 0.45)),
            ewald_kcut=conv_kwargs.get('ewald_kcut', 3.5),
            multi_chem=conv_kwargs.get('multi_chem', False),
            steinhardt=conv_kwargs.get('steinhardt', False),
            steinhardt_shells=conv_kwargs.get('steinhardt_shells', None),
            two_hop=conv_kwargs.get('two_hop', False),
            r_hop=conv_kwargs.get('r_hop', None))
        parts = [rep_23]

        if max_body >= 4:
            idx_i, idx_j, rij_vec, rij_dist, offsets, _ = \
                build_neighbor_data_torch(q_np, r_np, c_np, p, rcut, device)
            charges = torch.tensor(q_np, dtype=dtype, device=device)
            offsets_np = offsets.cpu().numpy()

            # ---- 4-body (vectorized quadruplets — solid angle) ----
            if dconvs_t is not None:
                rep_4b = torch.zeros(N, n_4b, dtype=dtype, device=device)
                dconvs_flat = dconvs_t.reshape(n_4b, dconvs_t.shape[-1])
                grid_4b = dconvs_t.shape[-1]
                omega_step = 2.0 * np.pi / grid_4b

                quad_i_list, quad_p_list, quad_q_list, quad_s_list = [], [], [], []
                for i in range(N):
                    start, end = offsets_np[i], offsets_np[i + 1]
                    nn = end - start
                    if nn < 3:
                        continue
                    for a in range(nn):
                        for b in range(a + 1, nn):
                            for cc in range(b + 1, nn):
                                quad_i_list.append(i)
                                quad_p_list.append(start + a)
                                quad_q_list.append(start + b)
                                quad_s_list.append(start + cc)

                if quad_i_list:
                    qi = torch.tensor(quad_i_list, dtype=torch.long, device=device)
                    qp = torch.tensor(quad_p_list, dtype=torch.long, device=device)
                    qq = torch.tensor(quad_q_list, dtype=torch.long, device=device)
                    qs = torch.tensor(quad_s_list, dtype=torch.long, device=device)

                    uij = rij_vec[qp] / rij_dist[qp].unsqueeze(1)
                    uik = rij_vec[qq] / rij_dist[qq].unsqueeze(1)
                    uil = rij_vec[qs] / rij_dist[qs].unsqueeze(1)

                    cross_kl = torch.cross(uik, uil, dim=1)
                    numerator = torch.abs((uij * cross_kl).sum(dim=1))
                    dij_ik = (uij * uik).sum(dim=1)
                    dij_il = (uij * uil).sum(dim=1)
                    dik_il = (uik * uil).sum(dim=1)
                    denominator = 1.0 + dij_ik + dij_il + dik_il
                    degen = (numerator < 1e-12) & (torch.abs(denominator) < 1e-12)
                    omega = torch.where(
                        degen,
                        torch.zeros_like(numerator),
                        2.0 * torch.atan2(numerator, denominator))
                    omega_idx = omega / omega_step

                    rij_n_q = rij_dist[qp]
                    rik_n_q = rij_dist[qq]
                    ril_n_q = rij_dist[qs]

                    fc_j = 0.5 * (torch.cos(torch.pi * rij_n_q / rcut) + 1.0)
                    fc_k = 0.5 * (torch.cos(torch.pi * rik_n_q / rcut) + 1.0)
                    fc_l = 0.5 * (torch.cos(torch.pi * ril_n_q / rcut) + 1.0)

                    z_j = charges[idx_j[qp]]
                    z_k = charges[idx_j[qq]]
                    z_l = charges[idx_j[qs]]

                    charge_4b = torch.pow(charges[qi] * z_j * z_k * z_l, 0.25)
                    atm_4b = (rij_n_q * rik_n_q * ril_n_q) ** n_atm_4b
                    pref_4b = (charge_4b * fc_j * fc_k * fc_l / atm_4b).unsqueeze(1)

                    vals_4b = _interp_multi(dconvs_flat, omega_idx) * pref_4b
                    rep_4b.scatter_add_(0, qi.unsqueeze(1).expand(-1, n_4b), vals_4b)

                parts.append(rep_4b)

            # ---- 5-body (vectorized quintuplets — OOP angle) ----
            if max_body >= 5 and fconvs_t is not None:
                rep_5b = torch.zeros(N, n_5b_feat, dtype=dtype, device=device)
                fconvs_flat = fconvs_t.reshape(n_5b_feat, fconvs_t.shape[-1])
                grid_5b = fconvs_t.shape[-1]
                fstep = np.pi / grid_5b

                quint_i_list, quint_p_list, quint_q_list, quint_s_list, quint_t_list = [], [], [], [], []
                for i in range(N):
                    start, end = offsets_np[i], offsets_np[i + 1]
                    nn = end - start
                    if nn < 4:
                        continue
                    for a in range(nn):
                        for b in range(a + 1, nn):
                            for cc in range(b + 1, nn):
                                for dd in range(cc + 1, nn):
                                    quint_i_list.append(i)
                                    quint_p_list.append(start + a)
                                    quint_q_list.append(start + b)
                                    quint_s_list.append(start + cc)
                                    quint_t_list.append(start + dd)

                if quint_i_list:
                    q5i = torch.tensor(quint_i_list, dtype=torch.long, device=device)
                    q5p = torch.tensor(quint_p_list, dtype=torch.long, device=device)
                    q5q = torch.tensor(quint_q_list, dtype=torch.long, device=device)
                    q5s = torch.tensor(quint_s_list, dtype=torch.long, device=device)
                    q5t = torch.tensor(quint_t_list, dtype=torch.long, device=device)

                    rij_5 = rij_vec[q5p]
                    rik_5 = rij_vec[q5q]
                    ril_5 = rij_vec[q5s]
                    rim_5 = rij_vec[q5t]

                    def _oop_batch(r1, r2, r3, r_oop):
                        v1 = r2 - r1
                        v2 = r3 - r1
                        n = torch.cross(v1, v2, dim=1)
                        n_norm = torch.linalg.norm(n, dim=1)
                        r_norm = torch.linalg.norm(r_oop, dim=1)
                        valid_n = (n_norm >= 1e-10) & (r_norm >= 1e-10)
                        denom = (r_norm * n_norm).clamp(min=1e-10)
                        cos_psi = (torch.abs((r_oop * n).sum(dim=1)) / denom).clamp(0.0, 1.0)
                        psi = torch.acos(cos_psi)
                        return torch.where(valid_n, psi, torch.zeros_like(psi))

                    rij_n5 = rij_dist[q5p]
                    rik_n5 = rij_dist[q5q]
                    ril_n5 = rij_dist[q5s]
                    rim_n5 = rij_dist[q5t]

                    fc5_j = 0.5 * (torch.cos(torch.pi * rij_n5 / rcut) + 1.0)
                    fc5_k = 0.5 * (torch.cos(torch.pi * rik_n5 / rcut) + 1.0)
                    fc5_l = 0.5 * (torch.cos(torch.pi * ril_n5 / rcut) + 1.0)
                    fc5_m = 0.5 * (torch.cos(torch.pi * rim_n5 / rcut) + 1.0)

                    z5_j = charges[idx_j[q5p]]
                    z5_k = charges[idx_j[q5q]]
                    z5_l = charges[idx_j[q5s]]
                    z5_m = charges[idx_j[q5t]]

                    charge_5b = torch.pow(charges[q5i] * z5_j * z5_k * z5_l * z5_m, 0.2)
                    atm_5b = (rij_n5 * rik_n5 * ril_n5 * rim_n5) ** n_atm_4b
                    pref_5b = (charge_5b * fc5_j * fc5_k * fc5_l * fc5_m / atm_5b).unsqueeze(1)

                    psi1 = _oop_batch(rij_5, rik_5, ril_5, rim_5)
                    psi2 = _oop_batch(rij_5, rik_5, rim_5, ril_5)
                    psi3 = _oop_batch(rij_5, ril_5, rim_5, rik_5)
                    psi4 = _oop_batch(rik_5, ril_5, rim_5, rij_5)

                    q5i_exp = q5i.unsqueeze(1).expand(-1, n_5b_feat)
                    for psi in (psi1, psi2, psi3, psi4):
                        vals_5b = _interp_multi(fconvs_flat, psi / fstep) * pref_5b
                        rep_5b.scatter_add_(0, q5i_exp, vals_5b)

                parts.append(rep_5b)

        # Concatenate all body orders
        rep = torch.cat(parts, dim=1)

        if pad_val > N:
            padding = torch.zeros(pad_val - N, rep.shape[1], dtype=dtype, device=device)
            rep = torch.cat([rep, padding], dim=0)

        all_reps.append(rep.cpu().numpy())

        if progress_bar and (struct_idx + 1) % 100 == 0:
            print("  %d/%d" % (struct_idx + 1, len(nuclear_charges)), flush=True)

    reps = np.array(all_reps)

    norm_factors = None
    if normalize:
        from cMBDF_periodic import normalize_per_element
        reps, norm_factors = normalize_per_element(reps, nuclear_charges, mode=norm_mode)

    return reps, norm_factors
