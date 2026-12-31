"""
Strong continuous-chemistry baselines for Leave-One-Element-Out OOD on mp_e_form:
  1. props_only:   Same Deep Sets MLP using ONLY the 5 continuous periodic-table
                   properties [Z/92, period, group, chi, r_vdW] (no crystal structure).
  2. pure_pcmbdf:  Same Deep Sets MLP using ONLY the frozen 78-D p-cMBDF features
                   (ZERO element IDs AND ZERO added periodic-table properties).

Evaluated on the exact same 6 held-out elements (Rb, Se, Sr, Zr, Ge, Ag; 26,915
unseen crystals) as ood_unseen_elements.json so every comparison is 100% controlled.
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

from matbench_v2_benchmark import _build_alchemical_table
from test_ood_unseen_elements import slice_structs

RESULTS_DIR = os.path.join(SCRIPT_DIR, 'results')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


class PlainDeepSetsMLP(nn.Module):
    def __init__(self, in_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 1),
        )
        self.skip = nn.Linear(in_dim, 1)

    def forward(self, x_atoms, struct_ids, n_structs):
        e_atom = (self.net(x_atoms) + self.skip(x_atoms)).squeeze(-1)
        out_sum = torch.zeros(n_structs, dtype=e_atom.dtype, device=e_atom.device)
        out_cnt = torch.zeros(n_structs, dtype=e_atom.dtype, device=e_atom.device)
        out_sum.scatter_add_(0, struct_ids, e_atom)
        out_cnt.scatter_add_(0, struct_ids, torch.ones_like(e_atom))
        return out_sum / out_cnt.clamp(min=1.0)


def train_plain_mlp(X_tr_feat, off_tr, y_tr, X_te_feat, off_te, y_te,
                    epochs=40, batch_size=256, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

    y_mu = float(np.mean(y_tr))
    y_sd = float(np.std(y_tr)) + 1e-12
    y_tr_n = ((y_tr - y_mu) / y_sd).astype(np.float32)

    n_tr = len(y_tr)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n_tr)
    n_val = max(1000, int(0.05 * n_tr))
    val_sub = perm[:n_val]
    fit_sub = perm[n_val:]

    model = PlainDeepSetsMLP(X_tr_feat.shape[1], hidden=128).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    loss_fn = nn.SmoothL1Loss(beta=0.05)

    def make_batch(X_all, off_all, idx_b):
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
        return torch.from_numpy(X_all[a_idx]).to(DEVICE), torch.from_numpy(s_ids).to(DEVICE)

    def eval_split(X_all, off_all, y_true, idx_eval):
        model.eval()
        preds = np.empty(len(idx_eval), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(idx_eval), 1024):
                b = idx_eval[i:i + 1024]
                xb, sb = make_batch(X_all, off_all, b)
                out = model(xb, sb, len(b)).cpu().numpy()
                preds[i:i + len(b)] = out * y_sd + y_mu
        return float(np.mean(np.abs(preds - y_true[idx_eval])))

    best_val = 1e9
    best_state = None
    for ep in range(epochs):
        model.train()
        order = rng.permutation(fit_sub)
        for i in range(0, len(order), batch_size):
            b = order[i:i + batch_size]
            xb, sb = make_batch(X_tr_feat, off_tr, b)
            yb = torch.from_numpy(y_tr_n[b]).to(DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb, sb, len(b)), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            vmae = eval_split(X_tr_feat, off_tr, y_tr, val_sub)
            if vmae < best_val:
                best_val = vmae
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    ood_mae = eval_split(X_te_feat, off_te, y_te, np.arange(len(y_te)))
    return {'val_id_mae': best_val, 'ood_mae': ood_mae}


def main():
    t0 = time.time()
    d_raw = np.load(os.path.join(SCRIPT_DIR, 'data', 'matbench_mp_e_form.npz'), allow_pickle=True)
    charges = d_raw['charges']
    y = d_raw['targets'].astype(np.float64)
    Z_flat = np.concatenate([np.asarray(c, dtype=np.int64) for c in charges])
    npz = np.load(os.path.join(RESULTS_DIR, 'pcmbdf_v3_78_mp_e_form.npz'))
    X_flat = npz['reps']
    offsets = npz['offsets'].astype(np.int64)

    pt_props = _build_alchemical_table()
    z_scaled = (np.arange(101, dtype=np.float64) / 92.0)[:, None]
    pt_full = np.hstack([z_scaled, pt_props])

    held_out = [(32, 'Ge'), (38, 'Sr'), (40, 'Zr'), (47, 'Ag'), (37, 'Rb'), (34, 'Se')]
    out_path = os.path.join(RESULTS_DIR, 'ood_unseen_elements.json')
    with open(out_path) as f:
        results = json.load(f)

    for z_star, sym in held_out:
        ts = time.time()
        has_z = np.array([np.any(q.astype(np.int64) == z_star) for q in charges], dtype=bool)
        tr_idx = np.where(~has_z)[0]
        te_idx = np.where(has_z)[0]
        X_tr, Z_tr, off_tr = slice_structs(X_flat, Z_flat, offsets, tr_idx)
        X_te, Z_te, off_te = slice_structs(X_flat, Z_flat, offsets, te_idx)
        y_tr, y_te = y[tr_idx], y[te_idx]

        # Standardize features strictly on train atoms
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-8)
        X_tr_s = np.clip((X_tr - mu) / sd, -10.0, 10.0).astype(np.float32)
        X_te_s = np.clip((X_te - mu) / sd, -10.0, 10.0).astype(np.float32)

        seen_z = np.unique(Z_tr.astype(np.int64))
        p_mu = pt_full[seen_z].mean(axis=0, keepdims=True)
        p_sd = pt_full[seen_z].std(axis=0, keepdims=True) + 1e-8
        pt_std = ((pt_full - p_mu) / p_sd).astype(np.float32)

        P_tr = pt_std[Z_tr.astype(np.int64)]
        P_te = pt_std[Z_te.astype(np.int64)]

        res_props = train_plain_mlp(P_tr, off_tr, y_tr, P_te, off_te, y_te, epochs=40)
        res_pure = train_plain_mlp(X_tr_s, off_tr, y_tr, X_te_s, off_te, y_te, epochs=40)

        results[sym]['props_only'] = res_props
        results[sym]['pure_pcmbdf_78d'] = res_pure
        print(f"  {sym:2s} ({time.time()-ts:.1f}s): props_only={res_props['ood_mae']:.4f} (ID={res_props['val_id_mae']:.4f}) "
              f"| pure_78d={res_pure['ood_mae']:.4f} (ID={res_pure['val_id_mae']:.4f}) "
              f"| 78d+props={results[sym]['continuous_78d']['ood_mae']:.4f}", flush=True)

    m_props = float(np.mean([r['props_only']['ood_mae'] for r in results.values()]))
    m_pure = float(np.mean([r['pure_pcmbdf_78d']['ood_mae'] for r in results.values()]))
    m_both = float(np.mean([r['continuous_78d']['ood_mae'] for r in results.values()]))
    print(f"\nSUMMARY ({time.time()-t0:.1f}s): props_only={m_props:.4f} | pure_78d={m_pure:.4f} | 78d+props={m_both:.4f}", flush=True)

    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Updated {out_path}", flush=True)


if __name__ == '__main__':
    main()
