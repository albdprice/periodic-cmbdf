"""
PRX-grade OOD test (Test 2A): Leave-One-Element-Out generalization on official
Matbench mp_e_form (132,752 crystals, 84 elements) using cached 78-D p-cMBDF v3 reps.

Compares:
  1. One-hot element-ID Deep Sets MLP (discrete species lookup -> unseen Z* gets uninitialized/mean emb)
  2. Continuous-chemistry Deep Sets MLP (NO element IDs: frozen 78-D p-cMBDF + continuous
     periodic-table properties [Z, period, group, electronegativity, r_vdW])
  3. Continuous Alchemical Local KRR (GPU Nystrom with continuous periodic-table kernel, NO delta_Z)

Held-out elements spanning 6 periodic-table families:
  Ge (Z=32, group 14), Sr (Z=38, group 2), Zr (Z=40, group 4),
  Ag (Z=47, group 11), Rb (Z=37, group 1), Se (Z=34, group 16).
"""
import os
import sys
import time
import json
import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, 'cMBDF'))

from matbench_v2_benchmark import (
    build_struct_ids, _build_alchemical_table,
)
from matbench_v3_extensions import AtomicDeepSetsMLP

RESULTS_DIR = os.path.join(SCRIPT_DIR, 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


class ContinuousChemDeepSetsMLP(nn.Module):
    """Per-atom Deep Sets MLP with ZERO discrete element IDs: uses only continuous
    periodic-table descriptors [Z/92, period, group, chi, r_vdW] + frozen p-cMBDF."""
    def __init__(self, in_dim, chem_dim=5, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim + chem_dim, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 1),
        )
        self.skip = nn.Linear(in_dim + chem_dim, 1)

    def forward(self, x_atoms, chem_atoms, struct_ids, n_structs):
        h = torch.cat([x_atoms, chem_atoms], dim=1)
        e_atom = (self.net(h) + self.skip(h)).squeeze(-1)
        out_sum = torch.zeros(n_structs, dtype=e_atom.dtype, device=e_atom.device)
        out_cnt = torch.zeros(n_structs, dtype=e_atom.dtype, device=e_atom.device)
        out_sum.scatter_add_(0, struct_ids, e_atom)
        out_cnt.scatter_add_(0, struct_ids, torch.ones_like(e_atom))
        return out_sum / out_cnt.clamp(min=1.0)


def slice_structs(X_flat, Z_flat, offsets, idx):
    lengths = offsets[idx + 1] - offsets[idx]
    starts = offsets[idx]
    total = int(lengths.sum())
    atom_idx = np.empty(total, dtype=np.int64)
    pos = 0
    for s, l in zip(starts, lengths):
        atom_idx[pos:pos + l] = np.arange(s, s + l, dtype=np.int64)
        pos += l
    sub_off = np.zeros(len(idx) + 1, dtype=np.int64)
    np.cumsum(lengths, out=sub_off[1:])
    return X_flat[atom_idx], Z_flat[atom_idx], sub_off


def train_ood_mlp(X_tr, Z_tr, off_tr, y_tr, X_te, Z_te, off_te, y_te,
                  mode='continuous', epochs=45, batch_size=256, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Global standardization strictly on train atoms (no per-element stats -> zero leakage on Z*)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd[sd < 1e-8] = 1.0
    X_tr_s = np.clip((X_tr - mu) / sd, -10.0, 10.0).astype(np.float32)
    X_te_s = np.clip((X_te - mu) / sd, -10.0, 10.0).astype(np.float32)

    y_mu = float(np.mean(y_tr))
    y_sd = float(np.std(y_tr)) + 1e-12
    y_tr_n = ((y_tr - y_mu) / y_sd).astype(np.float32)

    pt_props = _build_alchemical_table()  # (101, 4): [period, group, chi, r_vdw]
    z_scaled = (np.arange(101, dtype=np.float64) / 92.0)[:, None]
    pt_full = np.hstack([z_scaled, pt_props])  # (101, 5)
    # Standardize continuous chem props over seen train elements
    seen_z = np.unique(Z_tr.astype(np.int64))
    p_mu = pt_full[seen_z].mean(axis=0, keepdims=True)
    p_sd = pt_full[seen_z].std(axis=0, keepdims=True) + 1e-8
    pt_std = ((pt_full - p_mu) / p_sd).astype(np.float32)

    # 95/5 inner val split (strictly from train structures containing no Z*)
    n_tr = len(y_tr)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n_tr)
    n_val = max(1000, int(0.05 * n_tr))
    val_sub = perm[:n_val]
    fit_sub = perm[n_val:]

    if mode == 'continuous':
        model = ContinuousChemDeepSetsMLP(X_tr_s.shape[1], chem_dim=5, hidden=128).to(DEVICE)
    else:
        model = AtomicDeepSetsMLP(X_tr_s.shape[1], hidden_dim=128, emb_dim=16).to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    loss_fn = nn.SmoothL1Loss(beta=0.05)

    def make_batch(X_all, Z_all, off_all, idx_b):
        lens = off_all[idx_b + 1] - off_all[idx_b]
        starts = off_all[idx_b]
        tot = int(lens.sum())
        a_idx = np.empty(tot, dtype=np.int64)
        s_ids = np.empty(tot, dtype=np.int64)
        p = 0
        for bi, (st, ln) in enumerate(zip(starts, lens)):
            a_idx[p:p + ln] = np.arange(st, st + ln, dtype=np.int64)
            s_ids[p:p + ln] = bi
            p += ln
        xb = torch.from_numpy(X_all[a_idx]).to(DEVICE)
        zb = Z_all[a_idx].astype(np.int64)
        sb = torch.from_numpy(s_ids).to(DEVICE)
        if mode == 'continuous':
            cb = torch.from_numpy(pt_std[zb]).to(DEVICE)
            return xb, cb, sb
        else:
            return xb, torch.from_numpy(zb).to(DEVICE), sb

    def eval_split(X_all, Z_all, off_all, y_true, idx_eval):
        model.eval()
        preds = np.empty(len(idx_eval), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(idx_eval), 1024):
                b = idx_eval[i:i + 1024]
                xb, zb_or_c, sb = make_batch(X_all, Z_all, off_all, b)
                out = model(xb, zb_or_c, sb, len(b)).cpu().numpy()
                preds[i:i + len(b)] = out * y_sd + y_mu
        return float(np.mean(np.abs(preds - y_true[idx_eval]))), preds

    best_val = 1e9
    best_state = None
    for ep in range(epochs):
        model.train()
        order = rng.permutation(fit_sub)
        for i in range(0, len(order), batch_size):
            b = order[i:i + batch_size]
            xb, zb_or_c, sb = make_batch(X_tr_s, Z_tr, off_tr, b)
            yb = torch.from_numpy(y_tr_n[b]).to(DEVICE)
            opt.zero_grad(set_to_none=True)
            pred = model(xb, zb_or_c, sb, len(b))
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            vmae, _ = eval_split(X_tr_s, Z_tr, off_tr, y_tr, val_sub)
            if vmae < best_val:
                best_val = vmae
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

    # For one-hot mode, an unseen element Z* has an untouched random embedding vector;
    # also measure replacing unseen Z*'s embedding with the mean of seen embeddings (best-case fallback)
    te_idx = np.arange(len(y_te))
    if mode == 'onehot':
        mae_raw, _ = eval_split(X_te_s, Z_te, off_te, y_te, te_idx)
        with torch.no_grad():
            seen_t = torch.from_numpy(seen_z).to(DEVICE)
            mean_emb = model.elem_emb.weight[seen_t].mean(dim=0)
            mean_bias = model.elem_bias.weight[seen_t].mean(dim=0)
            unseen_z = np.setdiff1d(np.unique(Z_te.astype(np.int64)), seen_z)
            for uz in unseen_z:
                model.elem_emb.weight[int(uz)] = mean_emb
                model.elem_bias.weight[int(uz)] = mean_bias
        mae_fallback, _ = eval_split(X_te_s, Z_te, off_te, y_te, te_idx)
        return {'val_id_mae': best_val, 'ood_raw_mae': mae_raw, 'ood_mean_fallback_mae': mae_fallback}
    else:
        mae_ood, _ = eval_split(X_te_s, Z_te, off_te, y_te, te_idx)
        return {'val_id_mae': best_val, 'ood_mae': mae_ood}


def main():
    t0 = time.time()
    print(f"Running Leave-One-Element-Out OOD benchmark on {DEVICE}...", flush=True)
    d_raw = np.load(os.path.join(SCRIPT_DIR, 'data', 'matbench_mp_e_form.npz'), allow_pickle=True)
    charges = d_raw['charges']
    y = d_raw['targets'].astype(np.float64)
    Z_flat = np.concatenate([np.asarray(c, dtype=np.int64) for c in charges])
    npz = np.load(os.path.join(RESULTS_DIR, 'pcmbdf_v3_78_mp_e_form.npz'))
    X_flat = npz['reps']
    offsets = npz['offsets'].astype(np.int64)
    print(f"Loaded cached 78-D mp_e_form: {X_flat.shape}, N={len(y)}", flush=True)

    held_out = [(32, 'Ge'), (38, 'Sr'), (40, 'Zr'), (47, 'Ag'), (37, 'Rb'), (34, 'Se')]
    results = {}

    for z_star, sym in held_out:
        ts = time.time()
        has_z = np.array([np.any(q.astype(np.int64) == z_star) for q in charges], dtype=bool)
        tr_idx = np.where(~has_z)[0]
        te_idx = np.where(has_z)[0]
        X_tr, Z_tr, off_tr = slice_structs(X_flat, Z_flat, offsets, tr_idx)
        X_te, Z_te, off_te = slice_structs(X_flat, Z_flat, offsets, te_idx)
        y_tr, y_te = y[tr_idx], y[te_idx]

        dummy_mae = float(np.mean(np.abs(y_te - np.mean(y_tr))))
        res_cont = train_ood_mlp(X_tr, Z_tr, off_tr, y_tr, X_te, Z_te, off_te, y_te, mode='continuous', epochs=40)
        res_oh = train_ood_mlp(X_tr, Z_tr, off_tr, y_tr, X_te, Z_te, off_te, y_te, mode='onehot', epochs=40)

        results[sym] = {
            'Z': z_star,
            'n_train': int(len(tr_idx)),
            'n_ood_test': int(len(te_idx)),
            'dummy_mae': dummy_mae,
            'continuous_78d': res_cont,
            'onehot_78d': res_oh,
        }
        print(f"  {sym:2s} (Z={z_star}, n_test={len(te_idx):4d}, {time.time()-ts:.1f}s): "
              f"dummy={dummy_mae:.4f} | onehot_raw={res_oh['ood_raw_mae']:.4f} "
              f"| onehot_fallback={res_oh['ood_mean_fallback_mae']:.4f} "
              f"| cont_p-cMBDF={res_cont['ood_mae']:.4f} (ID_val={res_cont['val_id_mae']:.4f})", flush=True)

    mean_cont = float(np.mean([r['continuous_78d']['ood_mae'] for r in results.values()]))
    mean_oh_fb = float(np.mean([r['onehot_78d']['ood_mean_fallback_mae'] for r in results.values()]))
    mean_oh_raw = float(np.mean([r['onehot_78d']['ood_raw_mae'] for r in results.values()]))
    print(f"\nSUMMARY across 6 held-out elements ({time.time()-t0:.1f}s):", flush=True)
    print(f"  Mean OOD MAE — one-hot raw: {mean_oh_raw:.4f} | one-hot mean fallback: {mean_oh_fb:.4f} | continuous p-cMBDF: {mean_cont:.4f}", flush=True)

    out_path = os.path.join(RESULTS_DIR, 'ood_unseen_elements.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_path}", flush=True)


if __name__ == '__main__':
    main()
