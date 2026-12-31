"""
Compute 5-fold-averaged learning curves on matbench_dielectric using the
cached v2 (40d) and v3 (78d) representations on loki.

For every official Matbench fold k in 0..4 and each training size
N in [200, 500, 1000, 2000, 3811], draws nested subsamples strictly from fold k's
training pool, fits leak-free per-element normalization on the subsample, evaluates
on fold k's held-out test set, and reports mean and std across all 5 folds.
"""
import os
import sys
import time
import json
import numpy as np
from sklearn.model_selection import KFold

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, 'cMBDF'))

from matbench_v2_benchmark import (
    MATBENCH_SEED, build_struct_ids,
    fit_norm_factors_flat, apply_norm_flat,
    eval_elem_linear,
)
from matbench_v3_extensions import (
    eval_multigamma_local_krr_gpu, eval_atomic_deepsets_mlp,
)


def main():
    t0 = time.time()
    data_dir = os.path.join(SCRIPT_DIR, 'data')
    res_dir = os.path.join(SCRIPT_DIR, 'results')
    d = np.load(os.path.join(data_dir, 'matbench_dielectric.npz'), allow_pickle=True)
    charges = d['charges']
    targets = d['targets'].astype(np.float64)
    N = len(charges)
    z_flat = np.concatenate([np.asarray(c, dtype=np.int64) for c in charges])

    d40 = np.load(os.path.join(res_dir, 'pcmbdf_v2_40_dielectric.npz'))
    flat40, offsets = d40['reps'], d40['offsets']
    d78 = np.load(os.path.join(res_dir, 'pcmbdf_v3_78_dielectric.npz'))
    flat78 = d78['reps']
    struct_ids = build_struct_ids(offsets)

    n_grid = [200, 500, 1000, 2000, 3811]
    models = ['v2_40_elem_linear', 'v2_40_multigamma_krr', 'v3_78_multigamma_krr',
              'v2_40_deepsets_mlp', 'v3_78_deepsets_mlp']
    raw = {m: {str(n): [] for n in n_grid} for m in models}

    kf = KFold(n_splits=5, shuffle=True, random_state=MATBENCH_SEED)
    for fold, (train_pool, test_idx) in enumerate(kf.split(np.arange(N))):
        rng = np.random.default_rng(MATBENCH_SEED + fold)
        perm_pool = rng.permutation(train_pool)
        print(f"\n--- Dielectric 5-fold LC: Fold {fold} ---", flush=True)
        for n_tr in n_grid:
            n_eff = min(n_tr, len(perm_pool))
            tr_idx = perm_pool[:n_eff]
            tr_mask_s = np.zeros(N, dtype=bool)
            tr_mask_s[tr_idx] = True
            tr_atom_mask = tr_mask_s[struct_ids]

            n40 = apply_norm_flat(flat40, z_flat, fit_norm_factors_flat(flat40, z_flat, tr_atom_mask))
            n78 = apply_norm_flat(flat78, z_flat, fit_norm_factors_flat(flat78, z_flat, tr_atom_mask))
            M_ind = min(4500, max(1000, n_eff))

            m_el40, _, _ = eval_elem_linear(n40, z_flat, offsets, tr_idx, test_idx, targets, seed=fold)
            m_mg40, _, _ = eval_multigamma_local_krr_gpu(n40, z_flat, offsets, tr_idx, test_idx, targets, n_inducing=M_ind, seed=fold)
            m_mg78, _, _ = eval_multigamma_local_krr_gpu(n78, z_flat, offsets, tr_idx, test_idx, targets, n_inducing=M_ind, seed=fold)
            m_mlp40, _, _ = eval_atomic_deepsets_mlp(n40, z_flat, offsets, tr_idx, test_idx, targets, epochs=80, seed=fold)
            m_mlp78, _, _ = eval_atomic_deepsets_mlp(n78, z_flat, offsets, tr_idx, test_idx, targets, epochs=80, seed=fold)

            k = str(n_tr)
            raw['v2_40_elem_linear'][k].append(float(m_el40))
            raw['v2_40_multigamma_krr'][k].append(float(m_mg40))
            raw['v3_78_multigamma_krr'][k].append(float(m_mg78))
            raw['v2_40_deepsets_mlp'][k].append(float(m_mlp40))
            raw['v3_78_deepsets_mlp'][k].append(float(m_mlp78))
            print(f"  N={n_tr:4d}: el40={m_el40:.4f} | mg40={m_mg40:.4f} | mg78={m_mg78:.4f} | mlp40={m_mlp40:.4f} | mlp78={m_mlp78:.4f}", flush=True)

    summary = {'n_grid': n_grid, 'folds_raw': raw}
    for m in models:
        summary[m] = {str(n): float(np.mean(raw[m][str(n)])) for n in n_grid}
        summary[f'{m}_std'] = {str(n): float(np.std(raw[m][str(n)])) for n in n_grid}

    out_path = os.path.join(res_dir, 'dielectric_5fold_lc.json')
    with open(out_path, 'w') as fp:
        json.dump(summary, fp, indent=2)
    print(f"\nSaved 5-fold dielectric LC to {out_path} ({time.time()-t0:.1f}s)", flush=True)
    for m in models:
        vals = " -> ".join(f"{summary[m][str(n)]:.4f}" for n in n_grid)
        print(f"  {m:22s}: {vals}", flush=True)


if __name__ == '__main__':
    main()
