"""
Matbench v3 Extensions Benchmark for p-cMBDF:

Tests all 4 high-leverage extensions on official full Matbench 5-fold CV
(NO atom-count filter, leak-free per-fold normalization & inner validation)
AND the E1 controlled learning curve on mp_e_form:

  1. Multi-scale coupled 3-body channels: n_atm_list=(1.0, 3.0) (60-dim)
  2. Reciprocal-space (Ewald) 2-body features: ewald_kspace=True (+18-dim -> 78-dim total, O(1) species)
  3. Lightweight AtomicDeepSetsMLP (~25k params) on frozen 40-D and 78-D p-cMBDF
     (exact supercell invariance via per-atom scatter_mean; measures representation ceiling)
  4. High-M (up to M=12,000) Multi-gamma + Laplacian/RBF hybrid GPU InducingLocalKRR
     on frozen 40-D and 78-D p-cMBDF.

Fully resumable per task (caches .npz reps and per-task .json results).
"""

import os
import sys
import gc
import time
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error

NTHREADS = int(os.environ.get('PCM_THREADS', '36'))
os.environ.setdefault('OMP_NUM_THREADS', str(NTHREADS))
os.environ.setdefault('MKL_NUM_THREADS', str(NTHREADS))
torch.set_num_threads(NTHREADS)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, 'cMBDF'))

from cMBDF_periodic import (
    get_convolutions_element_specific, get_cmbdf_periodic,
)
from matbench_v2_benchmark import (
    MATBENCH_SEED, build_struct_ids,
    fit_norm_factors_flat, apply_norm_flat,
    eval_elem_linear, _fps_select,
)


# ======================================================================
# Flat v3 representation generation (multi-scale 3-body + Ewald k-space)
# ======================================================================
def generate_flat_v3(charges, coords, cells, cache_path,
                     rcut=6.0, n_atm=2.0, nAs=4,
                     alpha_list=[1.5, 5.0], n_list=[3.0, 5.0],
                     n_atm_list=(1.0, 3.0),
                     ewald_kspace=True,
                     ewald_etas=(0.15, 0.30, 0.45),
                     ewald_kcut=3.5,
                     chunk_size=4000):
    """Generate flat per-atom p-cMBDF v3 (40-D or 78-D multi-scale+Ewald) with caching."""
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        print("  Loaded cached reps: %s %s" % (cache_path, str(d['reps'].shape)), flush=True)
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

    from joblib import Parallel, delayed
    flat = None
    for lo in range(0, N, chunk_size):
        hi = min(lo + chunk_size, N)
        chunk_reps = Parallel(n_jobs=NTHREADS)(
            delayed(get_cmbdf_periodic)(
                np.asarray(charges[i], dtype=np.float64),
                np.asarray(coords[i], dtype=np.float64),
                np.asarray(cells[i], dtype=np.float64),
                (True, True, True),
                'None',
                None,
                rcut,
                n_atm,
                True,
                elem_convs,
                elem_to_idx,
                False,
                n_atm_list,
                ewald_kspace,
                ewald_etas,
                ewald_kcut,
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
    print("  Saved reps: %s %s (%.1fs, %.0f struct/s)" % (
        cache_path, str(flat.shape), gen_time, N / gen_time), flush=True)
    return flat, offsets, gen_time


# ======================================================================
# Improvement 3: Lightweight AtomicDeepSetsMLP (~25k params)
# ======================================================================
class AtomicDeepSetsMLP(nn.Module):
    """
    Compact per-atom Deep-Sets MLP operating on FROZEN p-cMBDF atomic features.

      eps_i = bias(Z_i) + MLP([x_i, emb(Z_i)])
      y_pred(S) = (1 / N_S) * sum_{i in S} eps_i

    Properties:
    - Exact permutation, rotational, translational, and supercell invariance.
    - ~25k parameters (10-200x smaller than CGCNN/SchNet/ALIGNN).
    - Directly probes the true information ceiling of fixed p-cMBDF features.
    """

    def __init__(self, in_dim, hidden_dim=128, emb_dim=16, n_elems=105, dropout=0.0):
        super().__init__()
        self.elem_emb = nn.Embedding(n_elems, emb_dim)
        self.elem_bias = nn.Embedding(n_elems, 1)
        nn.init.zeros_(self.elem_bias.weight)

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim + emb_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.act = nn.SiLU()
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x_atoms, z_atoms, struct_local_idx, n_structs):
        emb = self.elem_emb(z_atoms)
        h = self.in_proj(torch.cat([x_atoms, emb], dim=-1))
        h = self.act(h + self.res_block(h))
        eps = self.head(h).squeeze(-1) + self.elem_bias(z_atoms).squeeze(-1)

        out = torch.zeros(n_structs, dtype=eps.dtype, device=eps.device)
        cnt = torch.zeros(n_structs, dtype=eps.dtype, device=eps.device)
        out.index_add_(0, struct_local_idx, eps)
        cnt.index_add_(0, struct_local_idx, torch.ones_like(eps))
        return out / cnt.clamp(min=1.0)


def eval_atomic_deepsets_mlp(normed, z_flat, offsets, tr_idx, te_idx, targets,
                             hidden_dim=128, emb_dim=16,
                             epochs=80, batch_structs=512, lr=3e-3,
                             weight_decay=1e-4, seed=0):
    """Train leak-free AtomicDeepSetsMLP on GPU with inner validation early stopping."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    struct_ids = build_struct_ids(offsets)
    F = normed.shape[1]

    # Standardize features & targets strictly on training fold
    tr_mask_s = np.zeros(len(targets), dtype=bool)
    tr_mask_s[tr_idx] = True
    tr_atom_mask = tr_mask_s[struct_ids]

    mu = normed[tr_atom_mask].mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = normed[tr_atom_mask].std(axis=0, dtype=np.float64).astype(np.float32)
    sd[sd < 1e-12] = 1.0

    y_mean = float(targets[tr_idx].mean())
    y_std = float(targets[tr_idx].std())
    if y_std < 1e-12:
        y_std = 1.0

    # Inner train/val split (90/10) for model selection
    perm = rng.permutation(len(tr_idx))
    n_val = max(1, min(5000, int(0.10 * len(tr_idx))))
    val_s = tr_idx[perm[:n_val]]
    fit_s = tr_idx[perm[n_val:]]

    # Pre-scale all atoms once on CPU (float32), move batches to GPU
    X_all = ((normed - mu) / sd).astype(np.float32)
    # Clip extreme outliers (> 25 sigma) for stable MLP training
    np.clip(X_all, -25.0, 25.0, out=X_all)
    z_all = np.clip(z_flat, 0, 104).astype(np.int64)

    def gather_batch(s_batch):
        starts = offsets[s_batch]
        ends = offsets[s_batch + 1]
        lens = ends - starts
        total = int(lens.sum())
        a_idx = np.empty(total, dtype=np.int64)
        s_loc = np.empty(total, dtype=np.int64)
        pos = 0
        for bi in range(len(s_batch)):
            l = int(lens[bi])
            if l == 0:
                continue
            a_idx[pos:pos + l] = np.arange(starts[bi], ends[bi], dtype=np.int64)
            s_loc[pos:pos + l] = bi
            pos += l
        xb = torch.from_numpy(X_all[a_idx]).to(device, non_blocking=True)
        zb = torch.from_numpy(z_all[a_idx]).to(device, non_blocking=True)
        sl = torch.from_numpy(s_loc).to(device, non_blocking=True)
        yb = torch.from_numpy(((targets[s_batch] - y_mean) / y_std).astype(np.float32)).to(device, non_blocking=True)
        return xb, zb, sl, yb

    # Adjust epochs & batch size for dataset scale so small tasks don't underfit and large stay fast
    n_fit = len(fit_s)
    if n_fit < 3000:
        eff_bs = 64
        eff_epochs = max(epochs, 140)
    elif n_fit < 25000:
        eff_bs = 256
        eff_epochs = max(epochs, 100)
    else:
        eff_bs = batch_structs
        eff_epochs = epochs

    model = AtomicDeepSetsMLP(F, hidden_dim=hidden_dim, emb_dim=emb_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=eff_epochs, eta_min=1e-5)
    loss_fn = nn.L1Loss()

    # Pre-materialize validation batches
    val_batches = [gather_batch(val_s[lo:lo + 1024]) for lo in range(0, len(val_s), 1024)]

    best_val = 1e9
    best_state = None

    for ep in range(eff_epochs):
        model.train()
        order = rng.permutation(n_fit)
        for lo in range(0, n_fit, eff_bs):
            sb = fit_s[order[lo:lo + eff_bs]]
            xb, zb, sl, yb = gather_batch(sb)
            opt.zero_grad(set_to_none=True)
            pred = model(xb, zb, sl, len(sb))
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

        if (ep + 1) % 2 == 0 or ep == eff_epochs - 1:
            model.eval()
            val_err = 0.0
            with torch.no_grad():
                for xb, zb, sl, yb in val_batches:
                    p = model(xb, zb, sl, len(yb))
                    val_err += torch.abs(p - yb).sum().item()
            val_mae = (val_err / len(val_s)) * y_std
            if val_mae < best_val:
                best_val = val_mae
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    preds = np.empty(len(te_idx), dtype=np.float64)
    with torch.no_grad():
        for lo in range(0, len(te_idx), 1024):
            sb = te_idx[lo:lo + 1024]
            xb, zb, sl, _ = gather_batch(sb)
            p = model(xb, zb, sl, len(sb)).cpu().numpy()
            preds[lo:lo + len(sb)] = p * y_std + y_mean

    del model, val_batches, X_all
    if device == 'cuda':
        torch.cuda.empty_cache()

    return mean_absolute_error(targets[te_idx], preds), preds, {
        'n_params': n_params, 'val_mae': best_val, 'epochs': eff_epochs
    }


# ======================================================================
# Improvement 4: Multi-gamma + Laplacian/RBF High-M GPU InducingLocalKRR
# ======================================================================
def eval_multigamma_local_krr_gpu(normed, z_flat, offsets, tr_idx, te_idx, targets,
                                  n_inducing=10000,
                                  kernel_specs=None,
                                  alphas=[1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
                                  seed=0,
                                  struct_batch=8192):
    """
    High-M GPU InducingLocalKRR with Multi-scale / Multi-gamma Laplacian + RBF blend:

      k(x, u) = w1 * exp(-g1 * ||x - u||_1)
              + w2 * exp(-g2 * ||x - u||_1)
              + w3 * exp(-gr * ||x - u||_2^2)

    Positive convex combination of PD kernels -> strictly PD, zero extra matrix
    dimensions, captures both sharp local distortions and smooth global trends.
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    rng = np.random.default_rng(seed)
    struct_ids = build_struct_ids(offsets)
    F = normed.shape[1]

    if kernel_specs is None:
        # Scale default gammas inversely with feature dimension F (40 vs 78)
        s = 40.0 / float(F)
        kernel_specs = [
            # (name, w1, g1_lap, w2, g2_lap, w3, g3_rbf)
            ('lap_multi_sharp', 0.60, 0.08 * s, 0.40, 0.02 * s, 0.00, 0.0),
            ('lap_multi_med',   0.55, 0.05 * s, 0.45, 0.012 * s, 0.00, 0.0),
            ('lap_rbf_blend',   0.50, 0.06 * s, 0.25, 0.015 * s, 0.25, 0.008 * s),
            ('lap_rbf_sharp',   0.45, 0.10 * s, 0.25, 0.025 * s, 0.30, 0.015 * s),
        ]

    tr_mask_s = np.zeros(len(targets), dtype=bool)
    tr_mask_s[tr_idx] = True
    tr_atom_mask = tr_mask_s[struct_ids]

    mu = normed[tr_atom_mask].mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = normed[tr_atom_mask].std(axis=0, dtype=np.float64).astype(np.float32)
    sd[sd < 1e-12] = 1.0

    elems = np.unique(z_flat[tr_atom_mask])
    n_elems = len(elems)
    elem_to_idx = {int(z): i for i, z in enumerate(elems)}

    counts_per_elem = {int(z): int(np.sum(tr_atom_mask & (z_flat == z))) for z in elems}
    total_tr_atoms = sum(counts_per_elem.values())
    target_m = min(n_inducing, total_tr_atoms)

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
        inducing_by_elem[z] = torch.from_numpy(
            np.ascontiguousarray(X_z[sel_local], dtype=np.float32)).to(device)
        inducing_offsets[z] = (offset, offset + len(sel_local))
        offset += len(sel_local)
    M = offset
    n_cols = M + n_elems

    def eval_kernel_block(A, B, spec):
        _, w1, g1, w2, g2, w3, g3 = spec
        D1 = torch.cdist(A, B, p=1)
        K = w1 * torch.exp(-g1 * D1)
        if w2 > 0.0:
            K = K + w2 * torch.exp(-g2 * D1)
        del D1
        if w3 > 0.0:
            D2 = torch.cdist(A, B, p=2)
            K = K + w3 * torch.exp(-g3 * (D2 * D2))
            del D2
        return K

    def build_phi_batch(s_batch, spec):
        B = len(s_batch)
        Phi_b = torch.zeros((B, n_cols), dtype=torch.float64, device=device)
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
        X_b = (normed[atom_idx] - mu) / sd

        for z in np.unique(z_b):
            z = int(z)
            if z not in elem_to_idx:
                continue
            m = z_b == z
            A_z = torch.from_numpy(np.ascontiguousarray(X_b[m], dtype=np.float32)).to(device)
            ls_z = torch.from_numpy(local_s[m]).to(device)
            w_z = torch.from_numpy(inv_n[m]).to(device)

            e_col = M + elem_to_idx[z]
            Phi_b[:, e_col].index_add_(0, ls_z, w_z.to(torch.float64))

            U_z = inducing_by_elem[z]
            c0, c1 = inducing_offsets[z]
            K_au = eval_kernel_block(A_z, U_z, spec) * w_z.unsqueeze(1)
            Phi_b[:, c0:c1].index_add_(0, ls_z, K_au.to(torch.float64))
            del A_z, ls_z, w_z, K_au

        return Phi_b

    def accumulate_normal_eqs(s_indices, spec):
        ATA = torch.zeros((n_cols, n_cols), dtype=torch.float64, device=device)
        ATy = torch.zeros(n_cols, dtype=torch.float64, device=device)
        for lo in range(0, len(s_indices), struct_batch):
            sb = s_indices[lo:lo + struct_batch]
            Phi_b = build_phi_batch(sb, spec)
            yb = torch.from_numpy(targets[sb]).to(device=device, dtype=torch.float64)
            ATA += Phi_b.T @ Phi_b
            ATy += Phi_b.T @ yb
            del Phi_b, yb
        return ATA, ATy

    def build_reg_matrix(spec):
        Reg = torch.zeros((n_cols, n_cols), dtype=torch.float64, device=device)
        for z in elems:
            z = int(z)
            c0, c1 = inducing_offsets[z]
            U_z = inducing_by_elem[z]
            K_uu = eval_kernel_block(U_z, U_z, spec).to(torch.float64)
            K_uu.diagonal().add_(1e-6)
            Reg[c0:c1, c0:c1] = K_uu
            del K_uu
        return Reg

    def predict_batched(s_indices, coef, spec):
        preds = np.empty(len(s_indices), dtype=np.float64)
        for lo in range(0, len(s_indices), struct_batch):
            sb = s_indices[lo:lo + struct_batch]
            Phi_b = build_phi_batch(sb, spec)
            preds[lo:lo + len(sb)] = (Phi_b @ coef).cpu().numpy()
            del Phi_b
        return preds

    # Inner validation split
    n = len(tr_idx)
    perm = rng.permutation(n)
    n_val = max(1, min(4000, int(0.15 * n)))
    val_s = tr_idx[perm[:n_val]]
    fit_s = tr_idx[perm[n_val:]]

    best_spec, best_a, best_mae = kernel_specs[0], alphas[0], 1e9
    for spec in kernel_specs:
        ATA, ATy = accumulate_normal_eqs(fit_s, spec)
        K_mm = build_reg_matrix(spec)
        Phi_val = torch.cat([build_phi_batch(val_s[lo:lo + struct_batch], spec)
                             for lo in range(0, len(val_s), struct_batch)], dim=0)
        for a in alphas:
            A = ATA + a * K_mm
            A[M:, M:].diagonal().add_(min(a, 1e-6))
            A[:M, :M].diagonal().add_(1e-8)
            try:
                coef = torch.linalg.solve(A, ATy)
                pred_v = (Phi_val @ coef).cpu().numpy()
                mae = mean_absolute_error(targets[val_s], pred_v)
                if mae < best_mae:
                    best_mae, best_spec, best_a = mae, spec, a
            except Exception:
                pass
            del A
        del ATA, ATy, K_mm, Phi_val
        if device == 'cuda':
            torch.cuda.empty_cache()

    ATA, ATy = accumulate_normal_eqs(tr_idx, best_spec)
    K_mm = build_reg_matrix(best_spec)
    A = ATA + best_a * K_mm
    A[M:, M:].diagonal().add_(min(best_a, 1e-6))
    A[:M, :M].diagonal().add_(1e-8)
    coef = torch.linalg.solve(A, ATy)
    pred = predict_batched(te_idx, coef, best_spec)

    del ATA, ATy, K_mm, A, coef, inducing_by_elem
    if device == 'cuda':
        torch.cuda.empty_cache()

    return mean_absolute_error(targets[te_idx], pred), pred, {
        'spec': best_spec[0], 'alpha': best_a, 'M': M, 'val_mae': best_mae
    }


# ======================================================================
# Full v3 Matbench Suite Runner
# ======================================================================
def run_v3_suite(data_dir, out_dir, tasks, n_inducing_map):
    os.makedirs(out_dir, exist_ok=True)
    summary = {}

    for task_key, unit in tasks:
        task_json = os.path.join(out_dir, 'matbench_v3_%s.json' % task_key)
        if os.path.exists(task_json):
            with open(task_json, 'r') as fp:
                summary[task_key] = json.load(fp)
            print("\n  [SKIP/CACHED] Loaded %s" % task_json, flush=True)
            continue

        print("\n" + "=" * 78, flush=True)
        print("V3 TASK: matbench_%s [%s]" % (task_key, unit), flush=True)
        print("=" * 78, flush=True)

        d = np.load(os.path.join(data_dir, 'matbench_%s.npz' % task_key), allow_pickle=True)
        charges, coords, cells, targets = d['charges'], d['coords'], d['cells'], d['targets'].astype(np.float64)
        N = len(charges)
        z_flat = np.concatenate([np.asarray(c, dtype=np.int64) for c in charges])
        print("  Loaded %d structures, %d atoms, %d elements" % (
            N, len(z_flat), len(np.unique(z_flat))), flush=True)

        # 1) Frozen 40-D upgraded p-cMBDF (baseline for model ceiling comparison)
        cache_40 = os.path.join(out_dir, 'pcmbdf_v2_40_%s.npz' % task_key)
        flat40, offsets, gen_t40 = generate_flat_v3(
            charges, coords, cells, cache_40,
            n_atm_list=None, ewald_kspace=False)

        # 2) 78-D p-cMBDF v3: multi-scale 3-body (n_atm=1.0, 3.0) + reciprocal Ewald (+18)
        cache_78 = os.path.join(out_dir, 'pcmbdf_v3_78_%s.npz' % task_key)
        flat78, _, gen_t78 = generate_flat_v3(
            charges, coords, cells, cache_78,
            n_atm_list=(1.0, 3.0), ewald_kspace=True,
            ewald_etas=(0.15, 0.30, 0.45), ewald_kcut=3.5)

        kf = KFold(n_splits=5, shuffle=True, random_state=MATBENCH_SEED)
        struct_ids = build_struct_ids(offsets)
        M_ind = n_inducing_map[task_key]

        keys = [
            'v3_78_elem_linear',
            'v2_40_multigamma_krr',
            'v3_78_multigamma_krr',
            'v2_40_deepsets_mlp',
            'v3_78_deepsets_mlp',
        ]
        res = {k: [] for k in keys}
        meta_info = {}
        t_task = time.time()

        for fold, (tr_idx, te_idx) in enumerate(kf.split(np.arange(N))):
            t_f = time.time()
            tr_mask_s = np.zeros(N, dtype=bool)
            tr_mask_s[tr_idx] = True
            tr_atom_mask = tr_mask_s[struct_ids]

            # Leak-free per-element normalization strictly from train fold
            f40 = fit_norm_factors_flat(flat40, z_flat, tr_atom_mask)
            n40 = apply_norm_flat(flat40, z_flat, f40)
            f78 = fit_norm_factors_flat(flat78, z_flat, tr_atom_mask)
            n78 = apply_norm_flat(flat78, z_flat, f78)

            # A) 78-D ElementConditionedLinear (purely linear!)
            m_el78, _, _ = eval_elem_linear(
                n78, z_flat, offsets, tr_idx, te_idx, targets, seed=fold)
            res['v3_78_elem_linear'].append(float(m_el78))

            # B) 40-D High-M Multi-gamma Laplacian+RBF KRR
            m_mg40, _, info40 = eval_multigamma_local_krr_gpu(
                n40, z_flat, offsets, tr_idx, te_idx, targets,
                n_inducing=M_ind, seed=fold)
            res['v2_40_multigamma_krr'].append(float(m_mg40))

            # C) 78-D High-M Multi-gamma Laplacian+RBF KRR
            m_mg78, _, info78 = eval_multigamma_local_krr_gpu(
                n78, z_flat, offsets, tr_idx, te_idx, targets,
                n_inducing=M_ind, seed=fold)
            res['v3_78_multigamma_krr'].append(float(m_mg78))

            # D) 40-D Lightweight AtomicDeepSetsMLP (~25k params)
            m_mlp40, _, imlp40 = eval_atomic_deepsets_mlp(
                n40, z_flat, offsets, tr_idx, te_idx, targets,
                hidden_dim=128, emb_dim=16, epochs=80, seed=fold)
            res['v2_40_deepsets_mlp'].append(float(m_mlp40))

            # E) 78-D Lightweight AtomicDeepSetsMLP (~30k params)
            m_mlp78, _, imlp78 = eval_atomic_deepsets_mlp(
                n78, z_flat, offsets, tr_idx, te_idx, targets,
                hidden_dim=128, emb_dim=16, epochs=80, seed=fold)
            res['v3_78_deepsets_mlp'].append(float(m_mlp78))

            if fold == 0:
                meta_info = {
                    'M_40': info40['M'], 'spec_40': info40['spec'],
                    'M_78': info78['M'], 'spec_78': info78['spec'],
                    'mlp40_params': imlp40['n_params'],
                    'mlp78_params': imlp78['n_params'],
                }

            del n40, n78
            gc.collect()
            print(
                "  Fold %d (%.1fs): elin78=%.4f | mgKRR40=%.4f | mgKRR78=%.4f | "
                "mlp40=%.4f | mlp78=%.4f" % (
                    fold, time.time() - t_f, m_el78, m_mg40, m_mg78, m_mlp40, m_mlp78
                ), flush=True)

        agg = {
            'task': task_key, 'unit': unit, 'N': N,
            'gen_time_40_s': gen_t40, 'gen_time_78_s': gen_t78,
            'wall_time_s': time.time() - t_task,
            'meta': meta_info,
        }
        for k in keys:
            agg[k] = {
                'mean': float(np.mean(res[k])),
                'std': float(np.std(res[k])),
                'folds': res[k],
            }
        summary[task_key] = agg
        with open(task_json, 'w') as fp:
            json.dump(agg, fp, indent=2)

        print("\n  >>> V3 %s 5-fold summary (%s):" % (task_key, unit), flush=True)
        for k in keys:
            print("      %-24s: %.4f ± %.4f" % (k, agg[k]['mean'], agg[k]['std']), flush=True)

    with open(os.path.join(out_dir, 'matbench_v3_all.json'), 'w') as fp:
        json.dump(summary, fp, indent=2)
    return summary


def run_v3_e1_curves(data_dir, out_dir, n_grid=[1000, 3000, 10000, 30000]):
    """Run E1 controlled learning curves for v3 models on mp_e_form fold-0."""
    print("\n" + "=" * 78, flush=True)
    print("V3 E1 CONTROLLED LEARNING CURVE: mp_e_form (Fold-0 official split)")
    print("=" * 78, flush=True)

    d = np.load(os.path.join(data_dir, 'matbench_mp_e_form.npz'), allow_pickle=True)
    charges, coords, cells, targets = d['charges'], d['coords'], d['cells'], d['targets'].astype(np.float64)
    N = len(charges)
    z_flat = np.concatenate([np.asarray(c, dtype=np.int64) for c in charges])

    flat40, offsets, _ = generate_flat_v3(
        charges, coords, cells, os.path.join(out_dir, 'pcmbdf_v2_40_mp_e_form.npz'),
        n_atm_list=None, ewald_kspace=False)
    flat78, _, _ = generate_flat_v3(
        charges, coords, cells, os.path.join(out_dir, 'pcmbdf_v3_78_mp_e_form.npz'),
        n_atm_list=(1.0, 3.0), ewald_kspace=True)

    kf = KFold(n_splits=5, shuffle=True, random_state=MATBENCH_SEED)
    train_pool, test_idx = next(kf.split(np.arange(N)))
    rng = np.random.default_rng(MATBENCH_SEED)
    perm_pool = rng.permutation(train_pool)
    struct_ids = build_struct_ids(offsets)

    curves = {
        'n_grid': n_grid,
        'v3_78_elem_linear': {},
        'v2_40_multigamma_krr': {},
        'v3_78_multigamma_krr': {},
        'v2_40_deepsets_mlp': {},
        'v3_78_deepsets_mlp': {},
    }

    for n_tr in n_grid:
        t0 = time.time()
        tr_idx = perm_pool[:n_tr]
        tr_mask_s = np.zeros(N, dtype=bool)
        tr_mask_s[tr_idx] = True
        tr_atom_mask = tr_mask_s[struct_ids]

        n40 = apply_norm_flat(flat40, z_flat, fit_norm_factors_flat(flat40, z_flat, tr_atom_mask))
        n78 = apply_norm_flat(flat78, z_flat, fit_norm_factors_flat(flat78, z_flat, tr_atom_mask))
        M_ind = min(8000, max(2000, n_tr // 2))

        m_el78, _, _ = eval_elem_linear(n78, z_flat, offsets, tr_idx, test_idx, targets, seed=0)
        m_mg40, _, _ = eval_multigamma_local_krr_gpu(n40, z_flat, offsets, tr_idx, test_idx, targets, n_inducing=M_ind, seed=0)
        m_mg78, _, _ = eval_multigamma_local_krr_gpu(n78, z_flat, offsets, tr_idx, test_idx, targets, n_inducing=M_ind, seed=0)
        m_mlp40, _, _ = eval_atomic_deepsets_mlp(n40, z_flat, offsets, tr_idx, test_idx, targets, epochs=80, seed=0)
        m_mlp78, _, _ = eval_atomic_deepsets_mlp(n78, z_flat, offsets, tr_idx, test_idx, targets, epochs=80, seed=0)

        curves['v3_78_elem_linear'][str(n_tr)] = float(m_el78)
        curves['v2_40_multigamma_krr'][str(n_tr)] = float(m_mg40)
        curves['v3_78_multigamma_krr'][str(n_tr)] = float(m_mg78)
        curves['v2_40_deepsets_mlp'][str(n_tr)] = float(m_mlp40)
        curves['v3_78_deepsets_mlp'][str(n_tr)] = float(m_mlp78)
        print("  N=%5d (%.1fs): elin78=%.4f | mgKRR40=%.4f | mgKRR78=%.4f | mlp40=%.4f | mlp78=%.4f" % (
            n_tr, time.time() - t0, m_el78, m_mg40, m_mg78, m_mlp40, m_mlp78), flush=True)
        del n40, n78
        gc.collect()

    out_path = os.path.join(out_dir, 'e1_v3_learning_curves.json')
    with open(out_path, 'w') as fp:
        json.dump(curves, fp, indent=2)
    print("  Saved V3 E1 curves to %s" % out_path, flush=True)
    return curves


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='/home/albd/projects/cmbdf_v3/data')
    parser.add_argument('--out-dir', default='/home/albd/projects/cmbdf_v3/results')
    parser.add_argument('--mode', choices=['all', '5fold', 'e1'], default='all')
    args = parser.parse_args()

    tasks = [
        ('phonons', '1/cm'),
        ('dielectric', 'unitless'),
        ('perovskites', 'eV/atom'),
        ('mp_gap', 'eV'),
        ('mp_e_form', 'eV/atom'),
    ]
    # High-M inducing counts tailored to RTX 4090 (24 GB VRAM)
    n_inducing_map = {
        'phonons': 3000,
        'dielectric': 4500,
        'perovskites': 6000,
        'mp_gap': 10000,
        'mp_e_form': 10000,
    }

    if args.mode in ('all', '5fold'):
        run_v3_suite(args.data_dir, args.out_dir, tasks, n_inducing_map)
    if args.mode in ('all', 'e1'):
        run_v3_e1_curves(args.data_dir, args.out_dir)
