"""
PRX-grade periodic force + stress MLIP proof-of-concept (Test 2B):
Train a compact per-atom MLP on top of differentiable PyTorch p-cMBDF
(compute_rep_periodic_differentiable) on rattled & anisotropically strained
periodic FCC Cu (2x2x2, 32-atom supercell) configurations from ASE's many-body EMT
potential, comparing:
  1. Energy-only training
  2. Energy + Force + Lattice-Stress co-training
"""
import os
import sys
import time
import json
import numpy as np
import torch
import torch.nn as nn
from ase.build import bulk
from ase.calculators.emt import EMT

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, 'cMBDF'))

from cMBDF_periodic_torch import (
    get_convolutions_element_specific_torch,
    compute_rep_periodic_differentiable,
)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
RESULTS_DIR = os.path.join(SCRIPT_DIR, 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)


def generate_cu_dataset(n_configs=200, seed=42):
    rng = np.random.RandomState(seed)
    base = bulk('Cu', 'fcc', a=3.615, cubic=True).repeat((2, 2, 2))
    base_cell = np.array(base.get_cell(), dtype=np.float64)
    base_frac = base.get_scaled_positions()
    calc = EMT()

    configs = []
    for i in range(n_configs):
        atoms = base.copy()
        # Isotropic volume scaling +/- 5% + random shear strain +/- 2.5%
        iso = rng.uniform(-0.05, 0.05)
        shear = rng.uniform(-0.025, 0.025, size=(3, 3))
        shear = 0.5 * (shear + shear.T)
        eps = np.eye(3) * (1.0 + iso) + shear
        new_cell = base_cell @ eps
        atoms.set_cell(new_cell, scale_atoms=False)
        pos = base_frac @ new_cell + rng.normal(0.0, 0.10, size=(len(atoms), 3))
        atoms.set_positions(pos)
        atoms.calc = calc

        e = float(atoms.get_potential_energy())
        f = np.array(atoms.get_forces(), dtype=np.float64)        # (N, 3) eV/A
        s_voigt = np.array(atoms.get_stress(), dtype=np.float64)  # xx,yy,zz,yz,xz,xy eV/A^3
        # Full 3x3 symmetric Cauchy stress tensor (eV/A^3)
        stress = np.array([
            [s_voigt[0], s_voigt[5], s_voigt[4]],
            [s_voigt[5], s_voigt[1], s_voigt[3]],
            [s_voigt[4], s_voigt[3], s_voigt[2]],
        ], dtype=np.float64)
        # Convert to GPa (1 eV/A^3 = 160.217662 GPa)
        configs.append({
            'charges': atoms.get_atomic_numbers().astype(np.float64),
            'coords': pos,
            'cell': new_cell,
            'volume': float(abs(np.linalg.det(new_cell))),
            'energy': e,
            'forces': f,
            'stress': stress,
        })
    return configs


class PeriodicMLIP(nn.Module):
    def __init__(self, in_dim=40, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.skip = nn.Linear(in_dim, 1)

    def forward(self, rep_norm):
        return (self.net(rep_norm) + self.skip(rep_norm)).sum()


def compute_ef_stress(cfg, model, rconvs, aconvs, elem_idx_t, meta, mu_t, sd_t, e0, rcut=5.5):
    q_t = torch.tensor(cfg['charges'], dtype=torch.float64, device=DEVICE)
    r_t = torch.tensor(cfg['coords'], dtype=torch.float64, device=DEVICE, requires_grad=True)
    c_t = torch.tensor(cfg['cell'], dtype=torch.float64, device=DEVICE, requires_grad=True)
    # Use symmetric strain tensor around identity so dE/d_strain / V == exact Cauchy stress!
    strain = torch.zeros((3, 3), dtype=torch.float64, device=DEVICE, requires_grad=True)
    I3 = torch.eye(3, dtype=torch.float64, device=DEVICE)
    def_grad = I3 + 0.5 * (strain + strain.T)
    r_def = r_t @ def_grad
    c_def = c_t @ def_grad

    rep = compute_rep_periodic_differentiable(
        q_t, r_def, c_def, (True, True, True), rconvs, aconvs, meta,
        rcut=rcut, n_atm=2.0, elem_specific=True, elem_indices_t=elem_idx_t)
    rep_n = (rep - mu_t) / sd_t
    e_pred = model(rep_n) + e0 * len(cfg['charges'])

    grad_r, grad_strain = torch.autograd.grad(
        e_pred, (r_t, strain), create_graph=model.training, retain_graph=model.training
    )
    f_pred = -grad_r
    vol = torch.abs(torch.linalg.det(c_t))
    stress_pred = grad_strain / vol
    return e_pred, f_pred, stress_pred


def train_and_eval(train_cfgs, test_cfgs, rconvs, aconvs, elem_idx_t, meta, mu_t, sd_t, e0,
                   w_f=1.0, w_s=10.0, epochs=60, seed=42):
    torch.manual_seed(seed)
    model = PeriodicMLIP(in_dim=40, hidden=64).double().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    t0 = time.time()
    rng = np.random.RandomState(seed)
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(train_cfgs))
        for idx in order:
            cfg = train_cfgs[idx]
            opt.zero_grad(set_to_none=True)
            e_p, f_p, s_p = compute_ef_stress(cfg, model, rconvs, aconvs, elem_idx_t, meta, mu_t, sd_t, e0)
            e_t = torch.tensor(cfg['energy'], dtype=torch.float64, device=DEVICE)
            f_t = torch.tensor(cfg['forces'], dtype=torch.float64, device=DEVICE)
            s_t = torch.tensor(cfg['stress'], dtype=torch.float64, device=DEVICE)
            n_at = len(cfg['charges'])
            loss_e = ((e_p - e_t) / n_at) ** 2
            loss = loss_e
            if w_f > 0:
                loss = loss + w_f * torch.mean((f_p - f_t) ** 2)
            if w_s > 0:
                loss = loss + w_s * torch.mean((s_p - s_t) ** 2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

    model.eval()
    e_errs, f_true_all, f_pred_all, s_true_all, s_pred_all = [], [], [], [], []
    for cfg in test_cfgs:
        e_p, f_p, s_p = compute_ef_stress(cfg, model, rconvs, aconvs, elem_idx_t, meta, mu_t, sd_t, e0)
        e_errs.append(abs(float(e_p.item()) - cfg['energy']) / len(cfg['charges']) * 1000.0)  # meV/atom
        f_true_all.append(cfg['forces'].flatten())
        f_pred_all.append(f_p.detach().cpu().numpy().flatten())
        s_true_all.append(cfg['stress'].flatten() * 160.217662)  # GPa
        s_pred_all.append(s_p.detach().cpu().numpy().flatten() * 160.217662)

    ft = np.concatenate(f_true_all); fp = np.concatenate(f_pred_all)
    st = np.concatenate(s_true_all); sp = np.concatenate(s_pred_all)
    return {
        'train_time_s': round(time.time() - t0, 1),
        'n_params': int(sum(p.numel() for p in model.parameters())),
        'e_mae_mev_atom': float(np.mean(e_errs)),
        'f_mae_mev_A': float(np.mean(np.abs(fp - ft)) * 1000.0),
        'f_r2': float(1.0 - np.sum((fp - ft) ** 2) / np.sum((ft - ft.mean()) ** 2)),
        's_mae_gpa': float(np.mean(np.abs(sp - st))),
        's_r2': float(1.0 - np.sum((sp - st) ** 2) / np.sum((st - st.mean()) ** 2)),
    }


def main():
    print(f"Generating 160 rattled+strained periodic FCC Cu (32-atom) configs on {DEVICE}...", flush=True)
    cfgs = generate_cu_dataset(n_configs=160, seed=42)
    train_cfgs, test_cfgs = cfgs[:120], cfgs[120:]

    rconvs, aconvs, elem_to_idx, meta = get_convolutions_element_specific_torch(
        np.array([29.0]), rcut=5.5, device=DEVICE)
    elem_idx_t = torch.tensor([elem_to_idx[29]] * len(train_cfgs[0]['charges']),
                              dtype=torch.long, device=DEVICE)

    # Feature stats on train set
    reps_tr = []
    with torch.no_grad():
        for cfg in train_cfgs:
            rep = compute_rep_periodic_differentiable(
                torch.tensor(cfg['charges'], dtype=torch.float64, device=DEVICE),
                torch.tensor(cfg['coords'], dtype=torch.float64, device=DEVICE),
                torch.tensor(cfg['cell'], dtype=torch.float64, device=DEVICE),
                (True, True, True), rconvs, aconvs, meta,
                rcut=5.5, n_atm=2.0, elem_specific=True, elem_indices_t=elem_idx_t)
            reps_tr.append(rep.cpu().numpy())
    R_all = np.vstack(reps_tr)
    mu_t = torch.tensor(R_all.mean(axis=0, keepdims=True), dtype=torch.float64, device=DEVICE)
    sd_t = torch.tensor(np.maximum(R_all.std(axis=0, keepdims=True), 1e-8), dtype=torch.float64, device=DEVICE)
    e0 = float(np.mean([c['energy'] / len(c['charges']) for c in train_cfgs]))

    print("Training 1) Energy-only...", flush=True)
    res_e = train_and_eval(train_cfgs, test_cfgs, rconvs, aconvs, elem_idx_t, meta, mu_t, sd_t, e0,
                           w_f=0.0, w_s=0.0, epochs=50)
    print(f"  Energy-only: E={res_e['e_mae_mev_atom']:.2f} meV/at | F={res_e['f_mae_mev_A']:.1f} meV/A (R2={res_e['f_r2']:.4f}) | S={res_e['s_mae_gpa']:.3f} GPa (R2={res_e['s_r2']:.4f})", flush=True)

    print("Training 2) Energy + Force + Stress co-training...", flush=True)
    res_efs = train_and_eval(train_cfgs, test_cfgs, rconvs, aconvs, elem_idx_t, meta, mu_t, sd_t, e0,
                             w_f=2.0, w_s=25.0, epochs=50)
    print(f"  E+F+S:       E={res_efs['e_mae_mev_atom']:.2f} meV/at | F={res_efs['f_mae_mev_A']:.1f} meV/A (R2={res_efs['f_r2']:.4f}) | S={res_efs['s_mae_gpa']:.3f} GPa (R2={res_efs['s_r2']:.4f})", flush=True)

    out = {'energy_only': res_e, 'energy_force_stress': res_efs}
    out_path = os.path.join(RESULTS_DIR, 'periodic_force_stress_mlip.json')
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path}", flush=True)


if __name__ == '__main__':
    main()
