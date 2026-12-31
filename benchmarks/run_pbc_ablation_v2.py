"""
Fresh, verified PBC vs No-PBC ablation + representation ablation on official
Matbench mp_e_form fold-0 split using the upgraded p-cMBDF v2 codebase.

Isolates:
  1. Periodic (pbc=True) vs non-periodic cluster (pbc=False) across N = 1k, 3k, 10k, 30k
     using BOTH global mean KRR and ElementConditionedLinear / InducingLocalKRR
  2. Universal vs Element-specific (Alvarez vdW) + Per-element normalization ablation
"""
import os
import sys
import gc
import time
import json
import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

NTHREADS = int(os.environ.get('PCM_THREADS', '36'))
os.environ.setdefault('OMP_NUM_THREADS', str(NTHREADS))
os.environ.setdefault('MKL_NUM_THREADS', str(NTHREADS))

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, 'cMBDF'))

from joblib import Parallel, delayed
from cMBDF_periodic import (
    get_convolutions, get_convolutions_element_specific, get_cmbdf_periodic
)
from matbench_v2_benchmark import (
    MATBENCH_SEED, build_struct_ids,
    fit_norm_factors_flat, apply_norm_flat, pool_flat,
    eval_global_krr, eval_elem_linear, eval_inducing_local_krr_gpu,
)


def gen_subset(charges, coords, cells, indices, pbc, elem_specific=True, rcut=6.0):
    sub_q = [np.asarray(charges[i], dtype=np.float64) for i in indices]
    sub_r = [np.asarray(coords[i], dtype=np.float64) for i in indices]
    sub_c = [np.asarray(cells[i], dtype=np.float64) for i in indices]
    natoms = np.array([len(q) for q in sub_q], dtype=np.int64)
    offsets = np.zeros(len(indices) + 1, dtype=np.int64)
    np.cumsum(natoms, out=offsets[1:])

    all_elems = np.unique(np.concatenate([q.astype(np.int64) for q in sub_q]))
    if elem_specific:
        rconvs_arr, aconvs_es, elem_to_idx = get_convolutions_element_specific(all_elems, rcut=rcut)
        elem_convs = (rconvs_arr, aconvs_es)
        univ_convs = 'None'
    else:
        elem_convs, elem_to_idx = None, None
        univ_convs = get_convolutions(rcut=rcut, gradients=False)

    t0 = time.time()
    reps_list = Parallel(n_jobs=NTHREADS)(
        delayed(get_cmbdf_periodic)(
            sub_q[k], sub_r[k], sub_c[k], pbc, univ_convs, None,
            rcut, 2.0, elem_specific, elem_convs, elem_to_idx
        )
        for k in range(len(indices))
    )
    F = reps_list[0].shape[1]
    flat = np.zeros((offsets[-1], F), dtype=np.float32)
    for k, r in enumerate(reps_list):
        flat[offsets[k]:offsets[k + 1]] = r.astype(np.float32)
    z_flat = np.concatenate([q.astype(np.int64) for q in sub_q])
    print(f"  gen pbc={pbc[0]} elem={elem_specific}: {len(indices)} structs in {time.time()-t0:.1f}s", flush=True)
    return flat, z_flat, offsets


def main():
    data_dir = '/home/albd/projects/cmbdf/data'
    out_dir = '/home/albd/projects/cmbdf_v2/results'
    os.makedirs(out_dir, exist_ok=True)

    d = np.load(os.path.join(data_dir, 'matbench_mp_e_form.npz'), allow_pickle=True)
    charges, coords, cells, targets = d['charges'], d['coords'], d['cells'], d['targets'].astype(np.float64)
    N = len(charges)

    kf = KFold(n_splits=5, shuffle=True, random_state=MATBENCH_SEED)
    train_pool, test_idx = next(kf.split(np.arange(N)))
    rng = np.random.default_rng(MATBENCH_SEED)
    perm_pool = rng.permutation(train_pool)

    n_grid = [1000, 3000, 10000, 30000]
    # Use first 30k train + full 26,551 fold-0 test
    tr30 = perm_pool[:30000]
    eval_indices = np.concatenate([tr30, test_idx])
    y_eval = targets[eval_indices]
    te_local = np.arange(30000, len(eval_indices))

    results = {'n_grid': n_grid, 'pbc_true': {}, 'pbc_false': {}, 'ablation_10k': {}}

    # 1. PBC=True (reuse cached v2_40_mp_e_form.npz if available!)
    cache_pbc = os.path.join(out_dir, 'pcmbdf_v2_40_mp_e_form.npz')
    if os.path.exists(cache_pbc):
        dc = np.load(cache_pbc)
        full_flat, full_off = dc['reps'], dc['offsets']
        # Slice eval_indices into compact flat array
        nat = np.array([full_off[i + 1] - full_off[i] for i in eval_indices], dtype=np.int64)
        off_pbc = np.zeros(len(eval_indices) + 1, dtype=np.int64)
        np.cumsum(nat, out=off_pbc[1:])
        flat_pbc = np.empty((off_pbc[-1], full_flat.shape[1]), dtype=np.float32)
        for k, idx in enumerate(eval_indices):
            flat_pbc[off_pbc[k]:off_pbc[k + 1]] = full_flat[full_off[idx]:full_off[idx + 1]]
        z_pbc = np.concatenate([np.asarray(charges[i], dtype=np.int64) for i in eval_indices])
        del full_flat
        gc.collect()
        print("  Loaded PBC=True slice from cached v2 reps", flush=True)
    else:
        flat_pbc, z_pbc, off_pbc = gen_subset(charges, coords, cells, eval_indices, (True, True, True), True)

    # 2. PBC=False (isolated unit-cell cluster, smooth cutoff)
    flat_nopbc, z_nopbc, off_nopbc = gen_subset(charges, coords, cells, eval_indices, (False, False, False), True)

    for tag, flat, zf, off in [
        ('pbc_true', flat_pbc, z_pbc, off_pbc),
        ('pbc_false', flat_nopbc, z_nopbc, off_nopbc),
    ]:
        sids = build_struct_ids(off)
        results[tag] = {'elem_linear': {}, 'local_krr': {}, 'global_mean_krr': {}}
        for n_tr in n_grid:
            tr_loc = np.arange(n_tr)
            tr_m = np.zeros(len(eval_indices), dtype=bool)
            tr_m[tr_loc] = True
            normed = apply_norm_flat(flat, zf, fit_norm_factors_flat(flat, zf, tr_m[sids]))

            m_el, _, _ = eval_elem_linear(normed, zf, off, tr_loc, te_local, y_eval, seed=0)
            M_ind = min(5000, max(1500, n_tr // 3))
            m_lk, _, _ = eval_inducing_local_krr_gpu(
                normed, zf, off, tr_loc, te_local, y_eval,
                n_inducing=M_ind, alchemical_beta=0.25, seed=0)
            gm = pool_flat(normed, off, mode='mean')
            sc = StandardScaler()
            Xtr = sc.fit_transform(gm[tr_loc])
            Xte = sc.transform(gm[te_local])
            m_gk, _, _ = eval_global_krr(
                Xtr, y_eval[tr_loc], Xte, y_eval[te_local],
                gammas=[0.005, 0.01, 0.02, 0.05, 0.1], alphas=[1e-6, 1e-4, 1e-2], seed=0)

            results[tag]['elem_linear'][str(n_tr)] = float(m_el)
            results[tag]['local_krr'][str(n_tr)] = float(m_lk)
            results[tag]['global_mean_krr'][str(n_tr)] = float(m_gk)
            print(f"  {tag:9s} N={n_tr:5d}: elem_lin={m_el:.4f} | loc_krr={m_lk:.4f} | gmean_krr={m_gk:.4f}", flush=True)
            del normed, gm
            gc.collect()

    # 3. Clean ablation at N=10k: universal vs elem-specific, unnorm vs norm, sum vs mean vs elem_linear
    flat_univ, z_univ, off_univ = gen_subset(charges, coords, cells, eval_indices[:10000].tolist() + list(test_idx),
                                             (True, True, True), False)
    y_10k = targets[np.concatenate([tr30[:10000], test_idx])]
    tr10 = np.arange(10000)
    te10 = np.arange(10000, len(y_10k))
    sids_u = build_struct_ids(off_univ)
    tr_mu = np.zeros(len(y_10k), dtype=bool); tr_mu[tr10] = True

    # Universal unnorm (mean KRR) & norm (mean KRR + elem_linear)
    for label, arr_f in [
        ('univ_nonorm', flat_univ),
        ('univ_norm', apply_norm_flat(flat_univ, z_univ, fit_norm_factors_flat(flat_univ, z_univ, tr_mu[sids_u]))),
    ]:
        gm = pool_flat(arr_f, off_univ, mode='mean')
        sc = StandardScaler()
        m_gk, _, _ = eval_global_krr(
            sc.fit_transform(gm[tr10]), y_10k[tr10], sc.transform(gm[te10]), y_10k[te10],
            gammas=[0.005, 0.01, 0.02, 0.05, 0.1], alphas=[1e-6, 1e-4, 1e-2], seed=0)
        m_el, _, _ = eval_elem_linear(arr_f, z_univ, off_univ, tr10, te10, y_10k, seed=0)
        results['ablation_10k'][label] = {'global_mean_krr': float(m_gk), 'elem_linear': float(m_el)}
        print(f"  ablation 10k {label:12s}: gmean_krr={m_gk:.4f} | elem_lin={m_el:.4f}", flush=True)

    # Elem-specific unnorm vs norm at 10k (sum vs mean vs elem_linear)
    sids_p = build_struct_ids(off_pbc)
    tr_mp = np.zeros(len(eval_indices), dtype=bool); tr_mp[tr10] = True
    n_pbc = apply_norm_flat(flat_pbc, z_pbc, fit_norm_factors_flat(flat_pbc, z_pbc, tr_mp[sids_p]))
    for label, arr_f, pmode in [
        ('elem_nonorm_mean', flat_pbc, 'mean'),
        ('elem_norm_sum', n_pbc, 'sum'),
        ('elem_norm_mean', n_pbc, 'mean'),
    ]:
        gm = pool_flat(arr_f, off_pbc, mode=pmode)
        sc = StandardScaler()
        m_gk, _, _ = eval_global_krr(
            sc.fit_transform(gm[tr10]), y_eval[tr10], sc.transform(gm[te_local]), y_eval[te_local],
            gammas=[0.005, 0.01, 0.02, 0.05, 0.1], alphas=[1e-6, 1e-4, 1e-2], seed=0)
        m_el, _, _ = eval_elem_linear(arr_f, z_pbc, off_pbc, tr10, te_local, y_eval, seed=0)
        results['ablation_10k'][label] = {'global_krr': float(m_gk), 'elem_linear': float(m_el)}
        print(f"  ablation 10k {label:16s}: gkrr={m_gk:.4f} | elem_lin={m_el:.4f}", flush=True)

    out_path = os.path.join(out_dir, 'pbc_ablation_v2.json')
    with open(out_path, 'w') as fp:
        json.dump(results, fp, indent=2)
    print(f"Saved verified ablation to {out_path}", flush=True)


if __name__ == '__main__':
    main()
