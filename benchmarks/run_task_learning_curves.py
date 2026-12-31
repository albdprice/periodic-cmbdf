"""
Generate log-log learning curves on additional Matbench tasks (perovskites,
dielectric, phonons, mp_gap) reusing the cached v2 (40d) and v3 (78d) flat
per-atom .npz representations on loki.

For each task, fixes the official Matbench fold-0 test split
(KFold(5, shuffle=True, random_state=18012019)) and evaluates nested training
subsets drawn from the fold-0 training pool, recording both MAE and wall time.
"""
import os
import sys
import gc
import time
import json
import argparse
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


def run_task_curves(data_dir, res_dir, out_path):
    task_grids = {
        'phonons':     [100, 200, 400, 700, 1012],
        'dielectric':  [200, 500, 1000, 2000, 3811],
        'perovskites': [500, 1500, 4000, 8000, 15142],
        'mp_gap':      [1000, 3000, 10000, 30000, 84890],
    }

    all_curves = {}
    if os.path.exists(out_path):
        with open(out_path) as fp:
            all_curves = json.load(fp)

    for task_key, n_grid in task_grids.items():
        if task_key in all_curves:
            print(f"[SKIP] {task_key} already in {out_path}", flush=True)
            continue

        c40 = os.path.join(res_dir, f'pcmbdf_v2_40_{task_key}.npz')
        c78 = os.path.join(res_dir, f'pcmbdf_v3_78_{task_key}.npz')
        if not (os.path.exists(c40) and os.path.exists(c78)):
            print(f"[WAIT] Missing cached reps for {task_key}, skipping for now", flush=True)
            continue

        print("\n" + "=" * 72, flush=True)
        print(f"LEARNING CURVES: matbench_{task_key}  grid={n_grid}", flush=True)
        print("=" * 72, flush=True)

        d = np.load(os.path.join(data_dir, f'matbench_{task_key}.npz'), allow_pickle=True)
        charges = d['charges']
        targets = d['targets'].astype(np.float64)
        N = len(charges)
        z_flat = np.concatenate([np.asarray(c, dtype=np.int64) for c in charges])

        d40 = np.load(c40)
        flat40, offsets = d40['reps'], d40['offsets']
        d78 = np.load(c78)
        flat78 = d78['reps']

        kf = KFold(n_splits=5, shuffle=True, random_state=MATBENCH_SEED)
        train_pool, test_idx = next(kf.split(np.arange(N)))
        rng = np.random.default_rng(MATBENCH_SEED)
        perm_pool = rng.permutation(train_pool)
        struct_ids = build_struct_ids(offsets)

        curves = {
            'n_grid': n_grid,
            'v2_40_elem_linear': {},
            'v2_40_multigamma_krr': {},
            'v3_78_multigamma_krr': {},
            'v2_40_deepsets_mlp': {},
            'v3_78_deepsets_mlp': {},
            'times_s': {},
        }

        for n_tr in n_grid:
            n_eff = min(n_tr, len(perm_pool))
            tr_idx = perm_pool[:n_eff]
            tr_mask_s = np.zeros(N, dtype=bool)
            tr_mask_s[tr_idx] = True
            tr_atom_mask = tr_mask_s[struct_ids]

            n40 = apply_norm_flat(flat40, z_flat, fit_norm_factors_flat(flat40, z_flat, tr_atom_mask))
            n78 = apply_norm_flat(flat78, z_flat, fit_norm_factors_flat(flat78, z_flat, tr_atom_mask))

            M_ind = min(6000, max(1000, n_eff // 2))
            t0 = time.time()
            m_el40, _, _ = eval_elem_linear(n40, z_flat, offsets, tr_idx, test_idx, targets, seed=0)
            t_el40 = time.time() - t0

            t0 = time.time()
            m_mg40, _, _ = eval_multigamma_local_krr_gpu(n40, z_flat, offsets, tr_idx, test_idx, targets, n_inducing=M_ind, seed=0)
            t_mg40 = time.time() - t0

            t0 = time.time()
            m_mg78, _, _ = eval_multigamma_local_krr_gpu(n78, z_flat, offsets, tr_idx, test_idx, targets, n_inducing=M_ind, seed=0)
            t_mg78 = time.time() - t0

            t0 = time.time()
            m_mlp40, _, _ = eval_atomic_deepsets_mlp(n40, z_flat, offsets, tr_idx, test_idx, targets, epochs=80, seed=0)
            t_mlp40 = time.time() - t0

            t0 = time.time()
            m_mlp78, _, _ = eval_atomic_deepsets_mlp(n78, z_flat, offsets, tr_idx, test_idx, targets, epochs=80, seed=0)
            t_mlp78 = time.time() - t0

            key = str(n_eff)
            curves['v2_40_elem_linear'][key] = float(m_el40)
            curves['v2_40_multigamma_krr'][key] = float(m_mg40)
            curves['v3_78_multigamma_krr'][key] = float(m_mg78)
            curves['v2_40_deepsets_mlp'][key] = float(m_mlp40)
            curves['v3_78_deepsets_mlp'][key] = float(m_mlp78)
            curves['times_s'][key] = {
                'elem_linear_40': round(t_el40, 2),
                'multigamma_krr_40': round(t_mg40, 2),
                'multigamma_krr_78': round(t_mg78, 2),
                'deepsets_mlp_40': round(t_mlp40, 2),
                'deepsets_mlp_78': round(t_mlp78, 2),
            }
            print(f"  N={n_eff:5d}: elin40={m_el40:.4f} ({t_el40:.1f}s) | mg40={m_mg40:.4f} ({t_mg40:.1f}s) | "
                  f"mg78={m_mg78:.4f} ({t_mg78:.1f}s) | mlp40={m_mlp40:.4f} ({t_mlp40:.1f}s) | "
                  f"mlp78={m_mlp78:.4f} ({t_mlp78:.1f}s)", flush=True)

            del n40, n78
            gc.collect()

        all_curves[task_key] = curves
        with open(out_path, 'w') as fp:
            json.dump(all_curves, fp, indent=2)
        print(f"  Saved {task_key} curves to {out_path}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='/home/albd/projects/cmbdf_v3/data')
    parser.add_argument('--res-dir', default='/home/albd/projects/cmbdf_v3/results')
    parser.add_argument('--out', default='/home/albd/projects/cmbdf_v3/results/task_learning_curves.json')
    args = parser.parse_args()
    run_task_curves(args.data_dir, args.res_dir, args.out)
