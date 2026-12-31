"""
Re-verify QM9 atomization energy learning curve (N = 1k, 2k, 4k, 8k) using the
upgraded p-cMBDF v2 codebase (pbc=False, Alvarez vdW radii, linear interpolation,
atan2 angles, exact Hermite derivatives) with local delta-kernel KRR.
"""
import os
import sys
import time
import json
import numpy as np
import torch
from sklearn.metrics import mean_absolute_error

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, 'cMBDF'))

from cMBDF_periodic import generate_mbdf_periodic

ATOMIC_REFS = {1: -0.500273, 6: -37.846772, 7: -54.583861, 8: -75.064579, 9: -99.718730}
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def local_delta_kernel_gpu(X_a, Z_a, off_a, X_b, Z_b, off_b, sigma, batch_a=64):
    """Exact local atomic delta-Laplacian kernel K(A,B) = sum_{i in A, j in B} delta(Zi,Zj) exp(-||xi-xj||_1 / sigma)."""
    na = len(off_a) - 1
    nb = len(off_b) - 1
    K = np.zeros((na, nb), dtype=np.float64)
    Xb_t = torch.from_numpy(X_b.astype(np.float32)).to(DEVICE)
    Zb_t = torch.from_numpy(Z_b.astype(np.int64)).to(DEVICE)
    sb_ids = np.repeat(np.arange(nb, dtype=np.int64), np.diff(off_b))
    sb_t = torch.from_numpy(sb_ids).to(DEVICE)

    for lo in range(0, na, batch_a):
        hi = min(lo + batch_a, na)
        a0, a1 = off_a[lo], off_a[hi]
        Xa_t = torch.from_numpy(X_a[a0:a1].astype(np.float32)).to(DEVICE)
        Za_t = torch.from_numpy(Z_a[a0:a1].astype(np.int64)).to(DEVICE)
        sa_ids = np.repeat(np.arange(hi - lo, dtype=np.int64), np.diff(off_a[lo:hi + 1]))
        sa_t = torch.from_numpy(sa_ids).to(DEVICE)

        # Pairwise L1 distance on GPU
        D = torch.cdist(Xa_t, Xb_t, p=1.0)
        mask = (Za_t[:, None] == Zb_t[None, :])
        k_atom = torch.where(mask, torch.exp(-D / float(sigma)), torch.zeros_like(D))
        # Aggregate rows by sa_t -> (hi-lo, M_b), then cols by sb_t -> (hi-lo, nb)
        tmp = torch.zeros((hi - lo, Xb_t.shape[0]), dtype=torch.float32, device=DEVICE)
        tmp.index_add_(0, sa_t, k_atom)
        block = torch.zeros((hi - lo, nb), dtype=torch.float32, device=DEVICE)
        block.index_add_(1, sb_t, tmp)
        K[lo:hi] = block.cpu().numpy().astype(np.float64)
        del Xa_t, Za_t, sa_t, D, mask, k_atom, tmp, block
    del Xb_t, Zb_t, sb_t
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
    return K


def main():
    t0 = time.time()
    data = np.load('/home/albd/projects/cmbdf/data/qm9_parsed.npz', allow_pickle=True)
    all_charges = data['charges']
    all_coords = data['coords']
    all_energies = data['energies']
    N = len(all_charges)

    atomization = np.array([
        -(all_energies[i] - sum(ATOMIC_REFS[int(z)] for z in all_charges[i])) * 627.509
        for i in range(N)
    ], dtype=np.float64)

    rng = np.random.RandomState(42)
    perm = rng.permutation(N)
    test_idx = perm[:2000]
    pool_idx = perm[2000:10000]  # 8,000 train pool + 2,000 test = 10,000 molecules total
    sel_idx = np.concatenate([pool_idx, test_idx])

    sub_q = [np.asarray(all_charges[i], dtype=np.float64) for i in sel_idx]
    sub_r = [np.asarray(all_coords[i], dtype=np.float64) for i in sel_idx]
    sub_c = [np.eye(3, dtype=np.float64) * 50.0 for _ in sel_idx]

    print(f"Generating v2 p-cMBDF (pbc=False, rcut=10.0) for {len(sel_idx)} QM9 molecules...", flush=True)
    t_g = time.time()
    reps_pad = generate_mbdf_periodic(
        sub_q, sub_r, sub_c, pbc=(False, False, False),
        rcut=10.0, elem_specific=True, n_jobs=36,
    )
    print(f"Generated in {time.time()-t_g:.1f}s: {reps_pad.shape}", flush=True)

    # Flatten
    natoms = np.array([len(q) for q in sub_q], dtype=np.int64)
    offsets = np.zeros(len(sub_q) + 1, dtype=np.int64)
    np.cumsum(natoms, out=offsets[1:])
    X_flat = np.vstack([reps_pad[i, :natoms[i]] for i in range(len(sub_q))])
    Z_flat = np.concatenate([q.astype(np.int64) for q in sub_q])
    y_sel = atomization[sel_idx]

    # Test slice is indices [8000:10000]
    te_a0, te_a1 = offsets[8000], offsets[10000]
    X_te, Z_te = X_flat[te_a0:te_a1], Z_flat[te_a0:te_a1]
    off_te = offsets[8000:10001] - offsets[8000]
    y_te = y_sel[8000:10000]

    train_sizes = [1000, 2000, 4000, 8000]
    res = {'train_sizes': train_sizes, 'mae_kcal_mol': {}, 'best_sigma': {}}

    for n_tr in train_sizes:
        a0, a1 = offsets[0], offsets[n_tr]
        X_tr_raw, Z_tr = X_flat[a0:a1], Z_flat[a0:a1]
        off_tr = offsets[:n_tr + 1]
        y_tr = y_sel[:n_tr]

        # Standardize per feature on train atoms
        mu = X_tr_raw.mean(axis=0, keepdims=True)
        sd = np.maximum(X_tr_raw.std(axis=0, keepdims=True), 1e-8)
        X_tr = (X_tr_raw - mu) / sd
        X_te_s = (X_te - mu) / sd

        # Inner 85/15 validation for sigma & alpha
        n_val = max(150, int(0.15 * n_tr))
        fit_n = n_tr - n_val
        best_v, best_cfg = 1e9, None
        for sigma in [10.0, 25.0, 50.0, 100.0, 200.0]:
            K_all = local_delta_kernel_gpu(X_tr, Z_tr, off_tr, X_tr, Z_tr, off_tr, sigma)
            K_ff = K_all[:fit_n, :fit_n]
            K_vf = K_all[fit_n:, :fit_n]
            for alpha in [1e-8, 1e-6, 1e-4]:
                A = K_ff + alpha * np.eye(fit_n)
                c = np.linalg.solve(A, y_tr[:fit_n])
                vmae = mean_absolute_error(y_tr[fit_n:], K_vf @ c)
                if vmae < best_v:
                    best_v = vmae
                    best_cfg = (sigma, alpha)

        sigma, alpha = best_cfg
        K_tr = local_delta_kernel_gpu(X_tr, Z_tr, off_tr, X_tr, Z_tr, off_tr, sigma)
        K_te = local_delta_kernel_gpu(X_te_s, Z_te, off_te, X_tr, Z_tr, off_tr, sigma)
        coef = np.linalg.solve(K_tr + alpha * np.eye(n_tr), y_tr)
        mae = float(mean_absolute_error(y_te, K_te @ coef))
        res['mae_kcal_mol'][str(n_tr)] = mae
        res['best_sigma'][str(n_tr)] = sigma
        print(f"  QM9 v2 N={n_tr:4d}: MAE={mae:.3f} kcal/mol (sigma={sigma}, alpha={alpha})", flush=True)

    out_path = os.path.join(SCRIPT_DIR, 'results', 'qm9_v2_verified.json')
    with open(out_path, 'w') as f:
        json.dump(res, f, indent=2)
    print(f"Saved {out_path} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == '__main__':
    main()
