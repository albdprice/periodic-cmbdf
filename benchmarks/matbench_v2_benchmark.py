"""
Comprehensive, leak-free Matbench v2 Benchmark for Upgraded p-cMBDF.

Evaluates the upgraded p-cMBDF (complete Alvarez vdW radii, physical Gaussian
width scaling, exact Hermite derivatives, linear interpolation, atan2 angles)
across all 5 full official Matbench tasks (NO atom-count filter, canonical row
order, KFold(5, shuffle=True, random_state=18012019)) AND the E1 controlled
learning-curve protocol on mp_e_form (N = 1k, 3k, 10k, 30k on fold-0 test).

Models benchmarked (all strictly leak-free: normalization, scaling, inducing
selection, and hyperparameter tuning fit ONLY inside each training fold):
  1. global_mean_linear   : Mean pooling (supercell-invariant) + Ridge
  2. elem_linear          : ElementConditionedLinear (100% linear, element-resolved)
  3. global_mean_krr      : Mean pooling + Laplacian KRR (GPU-accelerated)
  4. local_delta_krr      : GPU InducingLocalKRR (stratified FPS atomic delta-kernel)
  5. local_alch_krr       : GPU InducingLocalKRR + continuous alchemical kernel
  6. local_delta_krr_en   : Same with extra_chem_weights=True (electronegativity 2b)

Also compares directly against cached old p-cMBDF v1 reps on odin to isolate
representation improvements vs model/pooling improvements.
"""

import os
import sys
import gc
import time
import json
import argparse
import numpy as np
import torch
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

NTHREADS = int(os.environ.get('PCM_THREADS', '36'))
os.environ.setdefault('OMP_NUM_THREADS', str(NTHREADS))
os.environ.setdefault('MKL_NUM_THREADS', str(NTHREADS))
torch.set_num_threads(NTHREADS)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, 'cMBDF'))

from cMBDF_periodic import (
    rvdw, pauling_en,
    generate_mbdf_periodic, get_convolutions_element_specific,
)

MATBENCH_SEED = 18012019


# ======================================================================
# Periodic-table coordinates for continuous alchemical kernel (Z=0..100)
# ======================================================================
def _build_alchemical_table():
    """Return (101, 4) standardized atomic properties: [period, group, EN, rvdw]."""
    period = np.zeros(101, dtype=np.float64)
    group = np.zeros(101, dtype=np.float64)
    # Row boundaries (noble gases at 2, 10, 18, 36, 54, 86)
    for z in range(1, 101):
        if z <= 2:
            period[z] = 1
            group[z] = 1 if z == 1 else 18
        elif z <= 10:
            period[z] = 2
            group[z] = z - 2 if z <= 4 else z + 8
        elif z <= 18:
            period[z] = 3
            group[z] = z - 10 if z <= 12 else z
        elif z <= 36:
            period[z] = 4
            group[z] = z - 18
        elif z <= 54:
            period[z] = 5
            group[z] = z - 36
        elif z <= 86:
            period[z] = 6
            if z <= 56:
                group[z] = z - 54
            elif z <= 71:
                group[z] = 3  # Lanthanides
            else:
                group[z] = z - 68
        else:
            period[z] = 7
            if z <= 88:
                group[z] = z - 86
            else:
                group[z] = 3  # Actinides

    props = np.stack([period, group, pauling_en[:101], rvdw[:101]], axis=1)
    # Standardize over real elements Z=1..95
    mu = props[1:96].mean(axis=0)
    sd = props[1:96].std(axis=0)
    sd[sd < 1e-8] = 1.0
    props = (props - mu) / sd
    return props


ALCH_PROPS = _build_alchemical_table()


# ======================================================================
# Flat representation generation & caching
# ======================================================================
def generate_flat_v2(charges, coords, cells, cache_path,
                     rcut=6.0, n_atm=2.0, nAs=4,
                     alpha_list=[1.5, 5.0], n_list=[3.0, 5.0],
                     extra_chem_weights=False, chunk_size=4000):
    """Generate upgraded p-cMBDF v2 flat per-atom representations with caching."""
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        print("  Loaded cached v2 reps: %s %s" % (cache_path, str(d['reps'].shape)), flush=True)
        return d['reps'], d['offsets'], float(d['gen_time'])

    N = len(charges)
    natoms = np.array([len(c) for c in charges], dtype=np.int64)
    offsets = np.zeros(N + 1, dtype=np.int64)
    np.cumsum(natoms, out=offsets[1:])

    all_elems = np.unique(np.concatenate([np.asarray(c, dtype=np.int64) for c in charges]))
    t0 = time.time()
    rconvs_arr, aconvs_es, elem_to_idx = get_convolutions_element_specific(
        all_elems, rcut=rcut, alpha_list=alpha_list, n_list=n_list, nAs=nAs)
    elem_convs = (rconvs_arr, aconvs_es)

    # Universal convs needed only if extra_chem_weights=True
    from cMBDF_periodic import get_convolutions
    univ_convs = 'None'
    if extra_chem_weights:
        univ_convs = get_convolutions(
            rcut=rcut, alpha_list=alpha_list, n_list=n_list, nAs=nAs, gradients=False)

    # Process in chunks using joblib across NTHREADS workers
    from joblib import Parallel, delayed
    from cMBDF_periodic import get_cmbdf_periodic

    flat = None
    for lo in range(0, N, chunk_size):
        hi = min(lo + chunk_size, N)
        chunk_reps = Parallel(n_jobs=NTHREADS)(
            delayed(get_cmbdf_periodic)(
                np.asarray(charges[i], dtype=np.float64),
                np.asarray(coords[i], dtype=np.float64),
                np.asarray(cells[i], dtype=np.float64),
                (True, True, True),
                univ_convs,
                None,
                rcut,
                n_atm,
                True,
                elem_convs,
                elem_to_idx,
                extra_chem_weights,
            )
            for i in range(lo, hi)
        )
        if flat is None:
            F = chunk_reps[0].shape[1]
            flat = np.zeros((offsets[-1], F), dtype=np.float32)
        for idx_local, rep_i in enumerate(chunk_reps):
            i = lo + idx_local
            flat[offsets[i]:offsets[i + 1]] = rep_i.astype(np.float32)
        del chunk_reps
        gc.collect()
        if (hi % (chunk_size * 5) == 0) or hi == N:
            el = time.time() - t0
            print("    gen %d/%d (%.1fs, %.0f struct/s)" % (hi, N, el, hi / el), flush=True)

    gen_time = time.time() - t0
    np.savez_compressed(cache_path, reps=flat, offsets=offsets, gen_time=np.array(gen_time))
    print("  Saved v2 reps: %s (%.1fs, %.0f struct/s)" % (cache_path, gen_time, N / gen_time), flush=True)
    return flat, offsets, gen_time


# ======================================================================
# Leak-free flat normalization & pooling helpers
# ======================================================================
def build_struct_ids(offsets):
    natoms = np.diff(offsets)
    return np.repeat(np.arange(len(natoms), dtype=np.int64), natoms)


def fit_norm_factors_flat(flat, z_flat, train_atom_mask):
    factors = {}
    zs = np.unique(z_flat[train_atom_mask])
    for z in zs:
        m = train_atom_mask & (z_flat == z)
        f = np.mean(np.abs(flat[m]), axis=0, dtype=np.float64)
        f[f < 1e-12] = 1.0
        factors[int(z)] = f.astype(np.float32)
    return factors


def apply_norm_flat(flat, z_flat, factors):
    normed = flat.copy()
    for z, f in factors.items():
        m = z_flat == z
        if np.any(m):
            normed[m] /= f
    return normed


def pool_flat(normed, offsets, mode='mean'):
    glob = np.add.reduceat(normed.astype(np.float64), offsets[:-1], axis=0)
    if mode == 'mean':
        natoms = np.diff(offsets).astype(np.float64)
        glob /= natoms[:, None]
    return glob


# ======================================================================
# Model 1: Global Mean + Linear Ridge
# ======================================================================
def eval_global_linear(X_tr, y_tr, X_te, y_te, alphas=[1e-4, 1e-2, 1.0, 10.0, 100.0], seed=0):
    rng = np.random.default_rng(seed)
    n = len(X_tr)
    perm = rng.permutation(n)
    n_val = max(1, min(4000, int(0.15 * n)))
    vi, ti = perm[:n_val], perm[n_val:]

    # Augment with bias column
    def aug(X):
        return np.hstack([X, np.ones((len(X), 1), dtype=np.float64)])

    Xt, Xv = aug(X_tr[ti]), aug(X_tr[vi])
    ATA = Xt.T @ Xt
    ATy = Xt.T @ y_tr[ti]
    best_a, best_mae = alphas[0], 1e9
    for a in alphas:
        A = ATA.copy()
        A[np.diag_indices(len(A) - 1)] += a
        w = np.linalg.solve(A, ATy)
        mae = mean_absolute_error(y_tr[vi], Xv @ w)
        if mae < best_mae:
            best_mae, best_a = mae, a

    Xall = aug(X_tr)
    A = Xall.T @ Xall
    A[np.diag_indices(len(A) - 1)] += best_a
    w = np.linalg.solve(A, Xall.T @ y_tr)
    pred = aug(X_te) @ w
    return mean_absolute_error(y_te, pred), pred, {'alpha': best_a}


# ======================================================================
# Model 2: ElementConditionedLinear (100% linear, element-resolved)
# ======================================================================
def eval_elem_linear(normed, z_flat, offsets, tr_idx, te_idx, targets,
                     alphas=[1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0], seed=0):
    """
    Closed-form element-conditioned linear ridge on flat arrays:
        y_pred(S) = (1/N_S) sum_{i in S} (w_{Z_i} . x_i + b_{Z_i})
    """
    struct_ids = build_struct_ids(offsets)
    natoms = np.diff(offsets).astype(np.float64)
    F = normed.shape[1]

    # Fit per-feature standardization strictly on training atoms
    tr_mask_s = np.zeros(len(targets), dtype=bool)
    tr_mask_s[tr_idx] = True
    tr_atom_mask = tr_mask_s[struct_ids]

    mu = normed[tr_atom_mask].mean(axis=0, dtype=np.float64)
    sd = normed[tr_atom_mask].std(axis=0, dtype=np.float64)
    sd[sd < 1e-12] = 1.0

    elems = np.unique(z_flat[tr_atom_mask])
    n_elems = len(elems)
    block = F + 1
    elem_to_col = np.full(120, -1, dtype=np.int64)
    for idx, z in enumerate(elems):
        elem_to_col[int(z)] = idx

    def build_design(s_indices):
        n_s = len(s_indices)
        X = np.zeros((n_s, n_elems * block), dtype=np.float64)
        # Map global struct id -> local row in [0, n_s)
        g2l = np.full(len(targets), -1, dtype=np.int64)
        g2l[s_indices] = np.arange(n_s, dtype=np.int64)
        local_rows = g2l[struct_ids]
        sel = local_rows >= 0

        rows_sel = local_rows[sel]
        z_sel = z_flat[sel]
        cols_sel = elem_to_col[z_sel]
        valid = cols_sel >= 0
        rows_sel = rows_sel[valid]
        cols_sel = cols_sel[valid]

        feats = (normed[sel][valid].astype(np.float64) - mu) / sd
        inv_n = 1.0 / natoms[struct_ids[sel][valid]]
        feats *= inv_n[:, None]

        # Vectorized accumulation per element (84 iterations, super fast)
        for e_idx in range(n_elems):
            m = cols_sel == e_idx
            if not np.any(m):
                continue
            r_e = rows_sel[m]
            c0 = e_idx * block
            np.add.at(X[:, c0:c0 + F], r_e, feats[m])
            np.add.at(X[:, c0 + F], r_e, inv_n[m])
        return X

    X_tr = build_design(tr_idx)
    X_te = build_design(te_idx)
    y_tr = targets[tr_idx]
    y_te = targets[te_idx]

    # Inner validation split for alpha selection
    rng = np.random.default_rng(seed)
    n = len(tr_idx)
    perm = rng.permutation(n)
    n_val = max(1, min(4000, int(0.15 * n)))
    vi, ti = perm[:n_val], perm[n_val:]

    # Use GPU if available for instant solve
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    Xt_t = torch.from_numpy(X_tr[ti]).to(device)
    Xv_t = torch.from_numpy(X_tr[vi]).to(device)
    yt_t = torch.from_numpy(y_tr[ti]).to(device)

    ATA = Xt_t.T @ Xt_t
    ATy = Xt_t.T @ yt_t
    n_p = X_tr.shape[1]
    diag_idx = torch.arange(n_p, device=device)
    is_bias = (diag_idx % block) == F

    best_a, best_mae = alphas[0], 1e9
    for a in alphas:
        reg = torch.where(is_bias, torch.full_like(diag_idx, min(a, 1e-6), dtype=torch.float64),
                          torch.full_like(diag_idx, a, dtype=torch.float64))
        A = ATA + torch.diag(reg)
        w = torch.linalg.solve(A, ATy)
        pred_v = (Xv_t @ w).cpu().numpy()
        mae = mean_absolute_error(y_tr[vi], pred_v)
        if mae < best_mae:
            best_mae, best_a = mae, a
    del Xt_t, Xv_t, yt_t, ATA, ATy
    if device == 'cuda':
        torch.cuda.empty_cache()

    # Refit on full training fold
    Xall_t = torch.from_numpy(X_tr).to(device)
    yall_t = torch.from_numpy(y_tr).to(device)
    ATA = Xall_t.T @ Xall_t
    ATy = Xall_t.T @ yall_t
    reg = torch.where(is_bias, torch.full_like(diag_idx, min(best_a, 1e-6), dtype=torch.float64),
                      torch.full_like(diag_idx, best_a, dtype=torch.float64))
    w = torch.linalg.solve(ATA + torch.diag(reg), ATy)
    pred = (torch.from_numpy(X_te).to(device) @ w).cpu().numpy()
    del Xall_t, yall_t, ATA, ATy, w
    if device == 'cuda':
        torch.cuda.empty_cache()

    return mean_absolute_error(y_te, pred), pred, {'alpha': best_a, 'val_mae': best_mae}


# ======================================================================
# Model 3: Global Mean + Laplacian KRR (GPU-blocked L1 kernel)
# ======================================================================
def l1_kernel_gpu(A, B, gamma, block=8192):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    At = torch.from_numpy(np.ascontiguousarray(A, dtype=np.float32))
    Bt = torch.from_numpy(np.ascontiguousarray(B, dtype=np.float32)).to(device)
    K = np.empty((A.shape[0], B.shape[0]), dtype=np.float32)
    for lo in range(0, A.shape[0], block):
        hi = min(lo + block, A.shape[0])
        D = torch.cdist(At[lo:hi].to(device), Bt, p=1)
        K[lo:hi] = torch.exp(-gamma * D).cpu().numpy()
        del D
    del Bt
    if device == 'cuda':
        torch.cuda.empty_cache()
    return K


def eval_global_krr(X_tr, y_tr, X_te, y_te, gammas, alphas, seed=0,
                    n_fit_tune=10000, n_val_tune=2000):
    rng = np.random.default_rng(seed)
    n = len(X_tr)
    if n <= n_fit_tune + n_val_tune:
        nf = int(0.8 * n)
        nv = n - nf
    else:
        nf, nv = n_fit_tune, n_val_tune
    perm = rng.permutation(n)
    fi, vi = perm[:nf], perm[nf:nf + nv]

    best_g, best_a, best_mae = gammas[0], alphas[0], 1e9
    for g in gammas:
        Kf = l1_kernel_gpu(X_tr[fi], X_tr[fi], g)
        Kv = l1_kernel_gpu(X_tr[vi], X_tr[fi], g)
        for a in alphas:
            K = Kf.copy()
            K[np.diag_indices_from(K)] += np.float32(a)
            try:
                c = np.linalg.solve(K, y_tr[fi].astype(np.float32))
                mae = mean_absolute_error(y_tr[vi], (Kv @ c).astype(np.float64))
                if mae < best_mae:
                    best_mae, best_g, best_a = mae, g, a
            except Exception:
                pass
            del K
        del Kf, Kv
        gc.collect()

    # Full training fold solve (float32 for large N > 30k, float64 otherwise)
    K = l1_kernel_gpu(X_tr, X_tr, best_g)
    K[np.diag_indices_from(K)] += np.float32(best_a)
    c = np.linalg.solve(K, y_tr.astype(np.float32))
    del K
    gc.collect()
    Kt = l1_kernel_gpu(X_te, X_tr, best_g)
    pred = (Kt @ c).astype(np.float64)
    del Kt, c
    gc.collect()
    return mean_absolute_error(y_te, pred), pred, {'gamma': best_g, 'alpha': best_a, 'val_mae': best_mae}


# ======================================================================
# Models 4 & 5: GPU InducingLocalKRR (Exact Delta + Continuous Alchemical)
# ======================================================================
def _fps_select(X, k, rng):
    """Fast greedy Farthest-Point Sampling in L1/L2 on a subsample for inducing diversity."""
    n = len(X)
    if k >= n:
        return np.arange(n, dtype=np.int64)
    # Cap candidate pool for very abundant elements (e.g., O with 1M atoms) to keep FPS < 0.2s
    pool_size = min(n, max(k * 8, 8000))
    if pool_size < n:
        pool_idx = rng.choice(n, size=pool_size, replace=False)
        Xp = X[pool_idx]
    else:
        pool_idx = np.arange(n, dtype=np.int64)
        Xp = X

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    Xt = torch.from_numpy(np.ascontiguousarray(Xp, dtype=np.float32)).to(device)
    chosen = np.empty(k, dtype=np.int64)
    first = int(rng.integers(0, len(Xp)))
    chosen[0] = first
    min_dist = torch.cdist(Xt, Xt[first:first + 1], p=1).squeeze(1)

    for j in range(1, k):
        nxt = int(torch.argmax(min_dist).item())
        chosen[j] = nxt
        d_new = torch.cdist(Xt, Xt[nxt:nxt + 1], p=1).squeeze(1)
        min_dist = torch.minimum(min_dist, d_new)

    del Xt, min_dist
    if device == 'cuda':
        torch.cuda.empty_cache()
    return pool_idx[chosen]


def eval_inducing_local_krr_gpu(normed, z_flat, offsets, tr_idx, te_idx, targets,
                                n_inducing=4000,
                                gammas=[0.01, 0.02, 0.05, 0.1],
                                alphas=[1e-6, 1e-4, 1e-2, 1e-1],
                                alchemical_beta=0.0,
                                alchemical_gamma_z=1.5,
                                alchemical_topk=6,
                                seed=0,
                                struct_batch=8192):
    """
    GPU-accelerated Inducing-Point / Nyström Local Atomic KRR:

      y_pred(S) = (1/N_S) sum_{i in S} [ b_{Z_i} + sum_m alpha_m K_species(Z_i, Z_m) exp(-gamma ||x_i - u_m||_1) ]

    - If alchemical_beta == 0.0: exact Kronecker delta_Z_i,Z_m local kernel.
    - If alchemical_beta > 0.0: hybrid (1 - beta)*delta + beta*exp(-gamma_z ||p(Z_i)-p(Z_m)||_1)
      truncated to top-K chemical congeners per element (shares strength to rare elements!).
    - Accumulates Phi^T Phi and Phi^T y in GPU batches (O(N_atoms * M / n_elems) memory & compute).
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    rng = np.random.default_rng(seed)
    struct_ids = build_struct_ids(offsets)
    natoms = np.diff(offsets).astype(np.float64)
    F = normed.shape[1]

    # Standardize atomic features strictly on training fold
    tr_mask_s = np.zeros(len(targets), dtype=bool)
    tr_mask_s[tr_idx] = True
    tr_atom_mask = tr_mask_s[struct_ids]

    mu = normed[tr_atom_mask].mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = normed[tr_atom_mask].std(axis=0, dtype=np.float64).astype(np.float32)
    sd[sd < 1e-12] = 1.0

    # Group training atoms by element and select stratified FPS inducing environments
    elems = np.unique(z_flat[tr_atom_mask])
    n_elems = len(elems)
    elem_to_idx = {int(z): i for i, z in enumerate(elems)}

    counts_per_elem = {}
    for z in elems:
        counts_per_elem[int(z)] = int(np.sum(tr_atom_mask & (z_flat == z)))
    total_tr_atoms = sum(counts_per_elem.values())
    target_m = min(n_inducing, total_tr_atoms)

    # Smooth power-0.6 allocation so rare elements get strong coverage while common ones get more
    weights = np.array([counts_per_elem[int(z)] ** 0.6 for z in elems], dtype=np.float64)
    quotas = np.maximum(1, np.round(target_m * weights / weights.sum()).astype(np.int64))
    for i, z in enumerate(elems):
        quotas[i] = min(quotas[i], counts_per_elem[int(z)])

    inducing_by_elem = {}
    inducing_offsets = {}
    offset = 0
    for i, z in enumerate(elems):
        z = int(z)
        m = tr_atom_mask & (z_flat == z)
        X_z = (normed[m] - mu) / sd
        sel_local = _fps_select(X_z, int(quotas[i]), rng)
        inducing_by_elem[z] = torch.from_numpy(np.ascontiguousarray(X_z[sel_local], dtype=np.float32)).to(device)
        inducing_offsets[z] = (offset, offset + len(sel_local))
        offset += len(sel_local)
    M = offset
    n_cols = M + n_elems

    # Precompute species coupling matrix (n_elems x n_elems)
    # K_sp[e_atom, e_ind]: coupling weight between atom element and inducing element
    if alchemical_beta > 0.0:
        P = ALCH_PROPS[elems]  # (n_elems, 4)
        D_alch = np.abs(P[:, None, :] - P[None, :, :]).sum(axis=-1)
        K_alch = np.exp(-alchemical_gamma_z * D_alch)
        K_sp = alchemical_beta * K_alch
        np.fill_diagonal(K_sp, 1.0)
        # Keep only top-K congeners per row for speed & sparsity
        congeners = {}
        for i, z in enumerate(elems):
            row = K_sp[i]
            top_idx = np.argsort(-row)[:min(alchemical_topk, n_elems)]
            congeners[int(z)] = [(int(elems[j]), float(row[j])) for j in top_idx if row[j] > 0.02]
    else:
        congeners = {int(z): [(int(z), 1.0)] for z in elems}

    def build_phi_batch(s_batch, gamma):
        """Build Phi_b on GPU of shape (len(s_batch), M + n_elems) in float64."""
        B = len(s_batch)
        Phi_b = torch.zeros((B, n_cols), dtype=torch.float64, device=device)

        # Gather atom slices for this batch of structures
        starts = offsets[s_batch]
        ends = offsets[s_batch + 1]
        lens = ends - starts
        total_b = int(lens.sum())
        if total_b == 0:
            return Phi_b

        atom_idx = np.empty(total_b, dtype=np.int64)
        local_s = np.empty(total_b, dtype=np.int64)
        inv_n = np.empty(total_b, dtype=np.float32)
        pos = 0
        for b_i in range(B):
            l = int(lens[b_i])
            if l == 0:
                continue
            atom_idx[pos:pos + l] = np.arange(starts[b_i], ends[b_i], dtype=np.int64)
            local_s[pos:pos + l] = b_i
            inv_n[pos:pos + l] = 1.0 / float(l)
            pos += l

        z_b = z_flat[atom_idx]
        X_b = (normed[atom_idx] - mu) / sd  # float32

        uniq_z = np.unique(z_b)
        for z in uniq_z:
            z = int(z)
            if z not in elem_to_idx:
                continue
            m = z_b == z
            A_z = torch.from_numpy(np.ascontiguousarray(X_b[m], dtype=np.float32)).to(device)
            ls_z = torch.from_numpy(local_s[m]).to(device)
            w_z = torch.from_numpy(inv_n[m]).to(device)

            # Element bias column
            e_col = M + elem_to_idx[z]
            Phi_b[:, e_col].index_add_(0, ls_z, w_z.to(torch.float64))

            # Kernel columns (exact delta or alchemical congeners)
            for z_ind, sp_w in congeners[z]:
                U_z = inducing_by_elem[z_ind]
                c0, c1 = inducing_offsets[z_ind]
                D = torch.cdist(A_z, U_z, p=1)
                K_au = torch.exp(-gamma * D) * (w_z * sp_w).unsqueeze(1)
                Phi_b[:, c0:c1].index_add_(0, ls_z, K_au.to(torch.float64))
                del D, K_au
            del A_z, ls_z, w_z

        return Phi_b

    def accumulate_normal_eqs(s_indices, gamma):
        ATA = torch.zeros((n_cols, n_cols), dtype=torch.float64, device=device)
        ATy = torch.zeros(n_cols, dtype=torch.float64, device=device)
        for lo in range(0, len(s_indices), struct_batch):
            sb = s_indices[lo:lo + struct_batch]
            Phi_b = build_phi_batch(sb, gamma)
            yb = torch.from_numpy(targets[sb]).to(device=device, dtype=torch.float64)
            ATA += Phi_b.T @ Phi_b
            ATy += Phi_b.T @ yb
            del Phi_b, yb
        return ATA, ATy

    def build_reg_matrix(gamma):
        """Block-diagonal (or alchemical) Nyström RKHS metric K_MM."""
        Reg = torch.zeros((n_cols, n_cols), dtype=torch.float64, device=device)
        if alchemical_beta == 0.0:
            for z in elems:
                z = int(z)
                c0, c1 = inducing_offsets[z]
                U_z = inducing_by_elem[z]
                D = torch.cdist(U_z, U_z, p=1)
                K_uu = torch.exp(-gamma * D).to(torch.float64)
                K_uu.diagonal().add_(1e-6)
                Reg[c0:c1, c0:c1] = K_uu
                del D, K_uu
        else:
            # Diagonal + block coupling across congeners (PSD via full alchemical K_MM)
            for i_z, z1 in enumerate(elems):
                z1 = int(z1)
                c0, c1 = inducing_offsets[z1]
                U1 = inducing_by_elem[z1]
                for z2, sp_w in congeners[z1]:
                    d0, d1 = inducing_offsets[z2]
                    U2 = inducing_by_elem[z2]
                    D = torch.cdist(U1, U2, p=1)
                    Reg[c0:c1, d0:d1] = sp_w * torch.exp(-gamma * D).to(torch.float64)
                    del D
            # Ensure symmetry and strict positive definiteness
            Reg[:M, :M] = 0.5 * (Reg[:M, :M] + Reg[:M, :M].T)
            Reg[:M, :M].diagonal().add_(1e-4)
        return Reg

    def predict_batched(s_indices, coef, gamma):
        preds = np.empty(len(s_indices), dtype=np.float64)
        for lo in range(0, len(s_indices), struct_batch):
            sb = s_indices[lo:lo + struct_batch]
            Phi_b = build_phi_batch(sb, gamma)
            preds[lo:lo + len(sb)] = (Phi_b @ coef).cpu().numpy()
            del Phi_b
        return preds

    # Inner validation split for (gamma, alpha) selection
    n = len(tr_idx)
    perm = rng.permutation(n)
    n_val = max(1, min(4000, int(0.15 * n)))
    val_s = tr_idx[perm[:n_val]]
    fit_s = tr_idx[perm[n_val:]]

    best_g, best_a, best_mae = gammas[0], alphas[0], 1e9
    for g in gammas:
        ATA, ATy = accumulate_normal_eqs(fit_s, g)
        K_mm = build_reg_matrix(g)
        Phi_val = torch.cat([build_phi_batch(val_s[lo:lo + struct_batch], g)
                             for lo in range(0, len(val_s), struct_batch)], dim=0)
        for a in alphas:
            A = ATA + a * K_mm
            # Tiny ridge on elemental bias + jitter for numerical stability
            A[M:, M:].diagonal().add_(min(a, 1e-6))
            A[:M, :M].diagonal().add_(1e-8)
            try:
                coef = torch.linalg.solve(A, ATy)
                pred_v = (Phi_val @ coef).cpu().numpy()
                mae = mean_absolute_error(targets[val_s], pred_v)
                if mae < best_mae:
                    best_mae, best_g, best_a = mae, g, a
            except Exception:
                pass
            del A
        del ATA, ATy, K_mm, Phi_val
        if device == 'cuda':
            torch.cuda.empty_cache()

    # Refit on full training fold with best (gamma, alpha)
    ATA, ATy = accumulate_normal_eqs(tr_idx, best_g)
    K_mm = build_reg_matrix(best_g)
    A = ATA + best_a * K_mm
    A[M:, M:].diagonal().add_(min(best_a, 1e-6))
    A[:M, :M].diagonal().add_(1e-8)
    coef = torch.linalg.solve(A, ATy)
    pred = predict_batched(te_idx, coef, best_g)

    del ATA, ATy, K_mm, A, coef, inducing_by_elem
    if device == 'cuda':
        torch.cuda.empty_cache()

    return mean_absolute_error(targets[te_idx], pred), pred, {
        'gamma': best_g, 'alpha': best_a, 'M': M, 'val_mae': best_mae
    }


# ======================================================================
# Runners: Official 5-Fold Matbench & E1 Learning Curve
# ======================================================================
def run_full_5fold(data_dir, out_dir, tasks, n_inducing_map, run_alch=True, run_en=False):
    os.makedirs(out_dir, exist_ok=True)
    summary = {}

    for task_key, unit, run_global_krr in tasks:
        task_json = os.path.join(out_dir, 'matbench_v2_%s.json' % task_key)
        if os.path.exists(task_json):
            with open(task_json, 'r') as fp:
                summary[task_key] = json.load(fp)
            print("\n  [SKIP/CACHED] Loaded existing %s" % task_json, flush=True)
            continue

        print("\n" + "=" * 78, flush=True)
        print("TASK: matbench_%s [%s]" % (task_key, unit), flush=True)
        print("=" * 78, flush=True)

        npz_path = os.path.join(data_dir, 'matbench_%s.npz' % task_key)
        d = np.load(npz_path, allow_pickle=True)
        charges, coords, cells, targets = d['charges'], d['coords'], d['cells'], d['targets'].astype(np.float64)
        N = len(charges)
        z_flat = np.concatenate([np.asarray(c, dtype=np.int64) for c in charges])
        print("  Loaded %d structures, %d total atoms, %d elements" % (
            N, len(z_flat), len(np.unique(z_flat))), flush=True)

        # Generate or load upgraded v2 reps (40-dim)
        rep_cache = os.path.join(out_dir, 'pcmbdf_v2_40_%s.npz' % task_key)
        flat, offsets, gen_time = generate_flat_v2(
            charges, coords, cells, rep_cache, rcut=6.0, n_atm=2.0, nAs=4,
            extra_chem_weights=False)

        # Optional EN-weighted variant (80-dim, O(1) species)
        flat_en = None
        if run_en:
            en_cache = os.path.join(out_dir, 'pcmbdf_v2_80en_%s.npz' % task_key)
            flat_en, _, gen_time_en = generate_flat_v2(
                charges, coords, cells, en_cache, rcut=6.0, n_atm=2.0, nAs=4,
                extra_chem_weights=True)

        kf = KFold(n_splits=5, shuffle=True, random_state=MATBENCH_SEED)
        struct_ids = build_struct_ids(offsets)
        M_ind = n_inducing_map[task_key]

        task_res = {
            'task': task_key, 'unit': unit, 'N': N, 'gen_time_s': gen_time,
            'dummy': [], 'global_mean_linear': [], 'elem_linear': [],
            'global_mean_krr': [], 'local_delta_krr': [],
        }
        if run_alch:
            task_res['local_alch_krr'] = []
        if run_en:
            task_res['local_delta_krr_en'] = []

        t_task = time.time()
        for fold, (tr_idx, te_idx) in enumerate(kf.split(np.arange(N))):
            t_f = time.time()
            y_tr, y_te = targets[tr_idx], targets[te_idx]
            dummy_mae = mean_absolute_error(y_te, np.full_like(y_te, y_tr.mean()))
            task_res['dummy'].append(float(dummy_mae))

            # Leak-free per-element normalization strictly from train fold
            tr_mask_s = np.zeros(N, dtype=bool)
            tr_mask_s[tr_idx] = True
            tr_atom_mask = tr_mask_s[struct_ids]
            factors = fit_norm_factors_flat(flat, z_flat, tr_atom_mask)
            normed = apply_norm_flat(flat, z_flat, factors)

            # Global mean-pooled features (supercell-invariant)
            g_mean = pool_flat(normed, offsets, mode='mean')
            sc = StandardScaler()
            Xtr_m = sc.fit_transform(g_mean[tr_idx])
            Xte_m = sc.transform(g_mean[te_idx])

            # 1. Global Mean + Linear Ridge
            mae_gl, _, _ = eval_global_linear(Xtr_m, y_tr, Xte_m, y_te, seed=fold)
            task_res['global_mean_linear'].append(float(mae_gl))

            # 2. ElementConditionedLinear (100% linear)
            mae_el, _, info_el = eval_elem_linear(
                normed, z_flat, offsets, tr_idx, te_idx, targets, seed=fold)
            task_res['elem_linear'].append(float(mae_el))

            # 3. Global Mean + Laplacian KRR (skip only if explicitly disabled)
            if run_global_krr:
                mae_gk, _, info_gk = eval_global_krr(
                    Xtr_m, y_tr, Xte_m, y_te,
                    gammas=[0.005, 0.01, 0.02, 0.05, 0.1],
                    alphas=[1e-6, 1e-4, 1e-2], seed=fold)
                task_res['global_mean_krr'].append(float(mae_gk))
            else:
                mae_gk = float('nan')

            # 4. GPU InducingLocalKRR (exact delta-kernel)
            mae_lk, _, info_lk = eval_inducing_local_krr_gpu(
                normed, z_flat, offsets, tr_idx, te_idx, targets,
                n_inducing=M_ind,
                gammas=[0.01, 0.02, 0.05, 0.1],
                alphas=[1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
                alchemical_beta=0.0, seed=fold)
            task_res['local_delta_krr'].append(float(mae_lk))

            # 5. GPU InducingLocalKRR + Continuous Alchemical Kernel
            mae_ak = float('nan')
            if run_alch:
                mae_ak, _, info_ak = eval_inducing_local_krr_gpu(
                    normed, z_flat, offsets, tr_idx, te_idx, targets,
                    n_inducing=M_ind,
                    gammas=[0.01, 0.02, 0.05, 0.1],
                    alphas=[1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
                    alchemical_beta=0.25, alchemical_gamma_z=1.5,
                    alchemical_topk=6, seed=fold)
                task_res['local_alch_krr'].append(float(mae_ak))

            # 6. Optional EN-weighted 80-dim variant
            mae_en = float('nan')
            if run_en and flat_en is not None:
                factors_en = fit_norm_factors_flat(flat_en, z_flat, tr_atom_mask)
                normed_en = apply_norm_flat(flat_en, z_flat, factors_en)
                mae_en, _, _ = eval_inducing_local_krr_gpu(
                    normed_en, z_flat, offsets, tr_idx, te_idx, targets,
                    n_inducing=M_ind,
                    gammas=[0.005, 0.01, 0.02, 0.05],
                    alphas=[1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
                    alchemical_beta=0.0, seed=fold)
                task_res['local_delta_krr_en'].append(float(mae_en))
                del normed_en

            del normed, g_mean
            gc.collect()
            print(
                "  Fold %d (%.1fs): dummy=%.4f | glin=%.4f | elin=%.4f | gkrr=%.4f | "
                "loc_d=%.4f (M=%d) | loc_alch=%.4f | loc_en=%.4f" % (
                    fold, time.time() - t_f, dummy_mae, mae_gl, mae_el,
                    mae_gk, mae_lk, info_lk['M'], mae_ak, mae_en
                ),
                flush=True
            )

        # Aggregate means/stds
        agg = {'task': task_key, 'unit': unit, 'N': N, 'gen_time_s': gen_time,
               'wall_time_s': time.time() - t_task}
        for k in ['dummy', 'global_mean_linear', 'elem_linear', 'global_mean_krr',
                  'local_delta_krr', 'local_alch_krr', 'local_delta_krr_en']:
            if k in task_res and len(task_res[k]) > 0:
                agg[k] = {
                    'mean': float(np.mean(task_res[k])),
                    'std': float(np.std(task_res[k])),
                    'folds': task_res[k],
                }
        summary[task_key] = agg
        with open(os.path.join(out_dir, 'matbench_v2_%s.json' % task_key), 'w') as fp:
            json.dump(agg, fp, indent=2)

        print("\n  >>> %s 5-fold CV summary (%s):" % (task_key, unit), flush=True)
        for k in ['dummy', 'global_mean_linear', 'elem_linear', 'global_mean_krr',
                  'local_delta_krr', 'local_alch_krr', 'local_delta_krr_en']:
            if k in agg:
                print("      %-22s: %.4f ± %.4f" % (k, agg[k]['mean'], agg[k]['std']), flush=True)

    with open(os.path.join(out_dir, 'matbench_v2_all.json'), 'w') as fp:
        json.dump(summary, fp, indent=2)
    return summary


def run_e1_learning_curve(data_dir, out_dir, n_grid=[1000, 3000, 10000, 30000]):
    """
    Match e1_baselines.py EXACTLY:
      - Fold-0 test split of matbench_mp_e_form (N=132,752, seed=18012019)
      - Nested training subsets [1k, 3k, 10k, 30k] from fold-0 training pool
      - Compare global_mean_krr, elem_linear, local_delta_krr, local_alch_krr
    """
    print("\n" + "=" * 78, flush=True)
    print("E1 CONTROLLED LEARNING CURVE: mp_e_form (Fold-0 official split)")
    print("=" * 78, flush=True)

    d = np.load(os.path.join(data_dir, 'matbench_mp_e_form.npz'), allow_pickle=True)
    charges, coords, cells, targets = d['charges'], d['coords'], d['cells'], d['targets'].astype(np.float64)
    N = len(charges)
    z_flat = np.concatenate([np.asarray(c, dtype=np.int64) for c in charges])

    rep_cache = os.path.join(out_dir, 'pcmbdf_v2_40_mp_e_form.npz')
    flat, offsets, gen_time = generate_flat_v2(
        charges, coords, cells, rep_cache, rcut=6.0, n_atm=2.0, nAs=4)

    kf = KFold(n_splits=5, shuffle=True, random_state=MATBENCH_SEED)
    train_pool, test_idx = next(kf.split(np.arange(N)))
    rng = np.random.default_rng(MATBENCH_SEED)
    perm_pool = rng.permutation(train_pool)

    struct_ids = build_struct_ids(offsets)
    curves = {
        'n_grid': n_grid,
        'gen_time_s': gen_time,
        'global_mean_krr': {},
        'elem_linear': {},
        'local_delta_krr': {},
        'local_alch_krr': {},
    }

    for n_tr in n_grid:
        tr_idx = perm_pool[:n_tr]
        t0 = time.time()
        tr_mask_s = np.zeros(N, dtype=bool)
        tr_mask_s[tr_idx] = True
        tr_atom_mask = tr_mask_s[struct_ids]
        factors = fit_norm_factors_flat(flat, z_flat, tr_atom_mask)
        normed = apply_norm_flat(flat, z_flat, factors)

        g_mean = pool_flat(normed, offsets, mode='mean')
        sc = StandardScaler()
        Xtr_m = sc.fit_transform(g_mean[tr_idx])
        Xte_m = sc.transform(g_mean[test_idx])

        mae_gk, _, _ = eval_global_krr(
            Xtr_m, targets[tr_idx], Xte_m, targets[test_idx],
            gammas=[0.005, 0.01, 0.02, 0.05, 0.1],
            alphas=[1e-6, 1e-4, 1e-2], seed=0)

        mae_el, _, _ = eval_elem_linear(
            normed, z_flat, offsets, tr_idx, test_idx, targets, seed=0)

        M_ind = min(5000, max(1500, n_tr // 3))
        mae_lk, _, _ = eval_inducing_local_krr_gpu(
            normed, z_flat, offsets, tr_idx, test_idx, targets,
            n_inducing=M_ind,
            gammas=[0.01, 0.02, 0.05, 0.1],
            alphas=[1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
            alchemical_beta=0.0, seed=0)

        mae_ak, _, _ = eval_inducing_local_krr_gpu(
            normed, z_flat, offsets, tr_idx, test_idx, targets,
            n_inducing=M_ind,
            gammas=[0.01, 0.02, 0.05, 0.1],
            alphas=[1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
            alchemical_beta=0.25, alchemical_gamma_z=1.5,
            alchemical_topk=6, seed=0)

        curves['global_mean_krr'][str(n_tr)] = float(mae_gk)
        curves['elem_linear'][str(n_tr)] = float(mae_el)
        curves['local_delta_krr'][str(n_tr)] = float(mae_lk)
        curves['local_alch_krr'][str(n_tr)] = float(mae_ak)
        print("  N=%5d (%.1fs): mean_krr=%.4f | elem_lin=%.4f | loc_delta=%.4f | loc_alch=%.4f" % (
            n_tr, time.time() - t0, mae_gk, mae_el, mae_lk, mae_ak), flush=True)
        del normed, g_mean
        gc.collect()

    out_path = os.path.join(out_dir, 'e1_v2_learning_curves.json')
    with open(out_path, 'w') as fp:
        json.dump(curves, fp, indent=2)
    print("  Saved E1 v2 learning curves to %s" % out_path, flush=True)
    return curves


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='/home/albd/projects/cmbdf/data')
    parser.add_argument('--out-dir', default='/home/albd/projects/cmbdf_v2/results')
    parser.add_argument('--mode', choices=['all', '5fold', 'e1'], default='all')
    parser.add_argument('--run-en', action='store_true')
    args = parser.parse_args()

    # For mp_e_form & mp_gap (100k+ structures), skip the slow O(N^3) global dense KRR
    # if we already have global_mean_krr at E1 (or keep it enabled for small/medium tasks
    # and run full 5-fold on all 5 tasks for elem_linear + local_delta_krr + local_alch_krr!)
    tasks = [
        ('phonons', '1/cm', True),
        ('dielectric', 'unitless', True),
        ('perovskites', 'eV/atom', True),
        ('mp_gap', 'eV', False),
        ('mp_e_form', 'eV/atom', False),
    ]
    n_inducing_map = {
        'phonons': 2500,
        'dielectric': 3500,
        'perovskites': 4500,
        'mp_gap': 6000,
        'mp_e_form': 6000,
    }

    if args.mode in ('all', '5fold'):
        run_full_5fold(args.data_dir, args.out_dir, tasks, n_inducing_map,
                       run_alch=True, run_en=args.run_en)
    if args.mode in ('all', 'e1'):
        run_e1_learning_curve(args.data_dir, args.out_dir)
