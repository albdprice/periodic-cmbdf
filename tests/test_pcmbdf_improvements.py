"""
Comprehensive validation suite for all p-cMBDF fixes and extensions:

1. Crystal symmetry (FCC Cu, BCC Fe, Diamond Si, NaCl, SrTiO3 perovskite)
2. Supercell invariance & unwrapped-coordinate robustness (machine precision)
3. Exact Numba vs PyTorch agreement (max_body=3,4,5; elem_specific=False/True; batched)
4. Physical vdW radii & exact Hermite derivative kernels
5. Autograd atomic forces AND lattice cell (stress) gradients vs finite differences
6. ML comparison on periodic crystals (sum vs mean pooling, ElementConditionedLinear,
   InducingLocalKRR, and exact supercell prediction invariance)
"""
import os
import sys
import time
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SCRIPT_DIR, 'cMBDF'))

from cMBDF_periodic import (
    rvdw, generate_mbdf_periodic, get_convolutions,
    get_convolutions_element_specific, normalize_per_element
)
from cMBDF_periodic_torch import (
    get_convolutions as get_convs_torch,
    get_convolutions_element_specific_torch,
    compute_rep_periodic_differentiable,
    generate_mbdf_periodic as generate_torch_periodic,
    generate_mbdf_periodic_batched,
)
from pcmbdf import generate_pcmbdf
from pcmbdf_models import (
    pool_representations, ElementNormalizer,
    ElementConditionedLinear, InducingLocalKRR
)


def make_test_crystals():
    """Return standard bulk crystal structures including a transition-metal perovskite."""
    # FCC Cu (4 atoms)
    a_cu = 3.615
    cu = (
        np.array([29.0] * 4),
        np.array([[0, 0, 0], [0, a_cu/2, a_cu/2], [a_cu/2, 0, a_cu/2], [a_cu/2, a_cu/2, 0]]),
        np.diag([a_cu] * 3),
    )
    # BCC Fe (2 atoms)
    a_fe = 2.87
    fe = (
        np.array([26.0, 26.0]),
        np.array([[0.0, 0.0, 0.0], [a_fe/2, a_fe/2, a_fe/2]]),
        np.diag([a_fe] * 3),
    )
    # Diamond Si (8 atoms)
    a_si = 5.43
    si = (
        np.array([14.0] * 8),
        np.array([
            [0, 0, 0], [a_si/4, a_si/4, a_si/4],
            [a_si/2, a_si/2, 0], [3*a_si/4, 3*a_si/4, a_si/4],
            [a_si/2, 0, a_si/2], [3*a_si/4, a_si/4, 3*a_si/4],
            [0, a_si/2, a_si/2], [a_si/4, 3*a_si/4, 3*a_si/4],
        ]),
        np.diag([a_si] * 3),
    )
    # NaCl (8 atoms)
    a_nacl = 5.64
    nacl = (
        np.array([11.0, 17.0, 11.0, 17.0, 11.0, 17.0, 17.0, 11.0]),
        np.array([
            [0, 0, 0], [a_nacl/2, 0, 0], [a_nacl/2, a_nacl/2, 0], [0, a_nacl/2, 0],
            [0, 0, a_nacl/2], [a_nacl/2, 0, a_nacl/2], [0, a_nacl/2, a_nacl/2], [a_nacl/2, a_nacl/2, a_nacl/2],
        ]),
        np.diag([a_nacl] * 3),
    )
    # Cubic perovskite SrTiO3 (5 atoms: Sr=38, Ti=22, 3x O=8)
    a_sto = 3.905
    sto = (
        np.array([38.0, 22.0, 8.0, 8.0, 8.0]),
        np.array([
            [0.0, 0.0, 0.0],
            [a_sto/2, a_sto/2, a_sto/2],
            [a_sto/2, a_sto/2, 0.0],
            [a_sto/2, 0.0, a_sto/2],
            [0.0, a_sto/2, a_sto/2],
        ]),
        np.diag([a_sto] * 3),
    )
    return {'Cu': cu, 'Fe': fe, 'Si': si, 'NaCl': nacl, 'SrTiO3': sto}


def make_supercell(q, r, cell, n=2):
    """Build an n x n x n supercell."""
    sc_q = np.tile(q, n**3)
    sc_r = []
    for ix in range(n):
        for iy in range(n):
            for iz in range(n):
                shift = ix * cell[0] + iy * cell[1] + iz * cell[2]
                for pos in r:
                    sc_r.append(pos + shift)
    return sc_q, np.array(sc_r), cell * n


def test_1_rvdw_and_hermite():
    print("=" * 72)
    print("TEST 1: Complete vdW Radii Table & Exact Hermite-Gaussian Kernels")
    print("=" * 72)
    # No 1.0 placeholders anywhere for Z=1..100
    assert np.all(rvdw[1:] > 1.15), "Found placeholder vdW radius <= 1.15!"
    # Check key transition metals and lanthanides
    for sym, z in [('Ti', 22), ('Fe', 26), ('Zr', 40), ('Mo', 42), ('La', 57), ('W', 74)]:
        print(f"  rvdw[{sym} (Z={z})] = {rvdw[z]:.2f} A")
        assert 1.5 <= rvdw[z] <= 3.0

    # Check Gaussian widths: H < C < Cs in radius => a1(H) > a1(C)=2.0 > a1(Cs)
    r_ref = 1.70
    a1_h = 2.0 * (r_ref / rvdw[1]) ** 2
    a1_c = 2.0 * (r_ref / rvdw[6]) ** 2
    a1_cs = 2.0 * (r_ref / rvdw[55]) ** 2
    assert a1_h > a1_c > a1_cs and abs(a1_c - 2.0) < 1e-12
    print(f"  Gaussian a1 scaling: H={a1_h:.3f} > C={a1_c:.3f} > Cs={a1_cs:.3f}  PASS")

    # Verify zero-mean property of Hermite derivative kernels m>=1 on a constant function
    from cMBDF import hermite_polynomial
    x = np.linspace(-10.0, 10.0, 20001)
    dx = x[1] - x[0]
    for a1 in [0.5, 2.0, 4.0]:
        sa = np.sqrt(a1)
        g = np.exp(-a1 * x**2) * np.sqrt(a1 / np.pi)
        assert abs(np.sum(g) * dx - 1.0) < 1e-8
        for deg in range(1, 6):
            fm = g * hermite_polynomial(sa * x, deg, 1.0) * (sa ** deg)
            integral = abs(np.sum(fm) * dx)
            assert integral < 1e-7, f"Non-zero integral {integral} for deg={deg}, a1={a1}"
    print("  Hermite derivative zero-DC orthogonality (deg 1..5, a1 in {0.5,2,4}): PASS")


def test_2_symmetry_and_supercell(crystals):
    print("\n" + "=" * 72)
    print("TEST 2: Symmetry, Supercell Invariance & Unwrapped Coordinates")
    print("=" * 72)

    for elem_spec in [False, True]:
        label = "elem_specific" if elem_spec else "universal"
        for name in ['Cu', 'Fe', 'Si']:
            q, r, c = crystals[name]
            rep = generate_mbdf_periodic(
                [q], [r], [c], rcut=6.0, elem_specific=elem_spec, n_jobs=1)[0]
            diff = max(np.max(np.abs(rep[i] - rep[0])) for i in range(1, len(q)))
            assert diff < 1e-12, f"{name} ({label}) symmetry failed: {diff}"
        # SrTiO3: 3 O atoms must be equivalent, Sr != Ti != O
        q, r, c = crystals['SrTiO3']
        rep_sto = generate_mbdf_periodic(
            [q], [r], [c], rcut=6.0, elem_specific=elem_spec, n_jobs=1)[0]
        o_diff = max(np.max(np.abs(rep_sto[i] - rep_sto[2])) for i in [3, 4])
        sr_ti_diff = np.max(np.abs(rep_sto[0] - rep_sto[1]))
        assert o_diff < 1e-12 and sr_ti_diff > 0.1
        print(f"  Symmetry ({label:13s}): Cu/Fe/Si/SrTiO3 O-O diff={o_diff:.2e}, Sr-Ti={sr_ti_diff:.3f}  PASS")

    # Supercell invariance: BCC Fe unit cell vs 2x2x2 supercell (previously 3.3e-6!)
    q_fe, r_fe, c_fe = crystals['Fe']
    q_sc, r_sc, c_sc = make_supercell(q_fe, r_fe, c_fe, n=2)
    rep_uc = generate_mbdf_periodic([q_fe], [r_fe], [c_fe], rcut=6.0, elem_specific=True, n_jobs=1)[0]
    rep_sc = generate_mbdf_periodic([q_sc], [r_sc], [c_sc], rcut=6.0, elem_specific=True, n_jobs=1)[0]
    sc_diff = np.max(np.abs(rep_uc[0] - rep_sc[0]))
    sc_equiv = max(np.max(np.abs(rep_sc[i] - rep_sc[0])) for i in range(1, len(q_sc)))
    print(f"  Supercell invariance (Fe UC vs 2x2x2): max diff = {sc_diff:.2e}, equiv = {sc_equiv:.2e}")
    assert sc_diff < 1e-12 and sc_equiv < 1e-12, f"Supercell diff too large: {sc_diff}"

    # Unwrapped coordinates: shift atom 1 by +3 lattice vectors along x, -2 along y
    r_unwrap = r_fe.copy()
    r_unwrap[1] = r_unwrap[1] + 3.0 * c_fe[0] - 2.0 * c_fe[1]
    rep_unwrap = generate_mbdf_periodic([q_fe], [r_unwrap], [c_fe], rcut=6.0, elem_specific=True, n_jobs=1)[0]
    unwrap_diff = np.max(np.abs(rep_uc - rep_unwrap))
    print(f"  Unwrapped coords invariance (+3a, -2b): max diff = {unwrap_diff:.2e}  PASS")
    assert unwrap_diff < 1e-12

    # Extra O(1) electronegativity weights test
    q_sto, r_sto, c_sto = crystals['SrTiO3']
    rep_en = generate_mbdf_periodic(
        [q_sto], [r_sto], [c_sto], rcut=6.0, elem_specific=True,
        extra_chem_weights=True, n_jobs=1)[0]
    assert rep_en.shape == (5, 80)
    o_en_diff = max(np.max(np.abs(rep_en[i] - rep_en[2])) for i in [3, 4])
    assert o_en_diff < 1e-12
    print(f"  Electronegativity 2-body channels: shape={rep_en.shape}, O-O diff={o_en_diff:.2e}  PASS")


def test_3_numba_vs_torch(crystals):
    print("\n" + "=" * 72)
    print("TEST 3: Exact Numba vs PyTorch Agreement (max_body=3,4,5 & Batched)")
    print("=" * 72)
    q_sto, r_sto, c_sto = crystals['SrTiO3']
    q_nacl, r_nacl, c_nacl = crystals['NaCl']

    for elem_spec in [False, True]:
        for max_body in [3, 4, 5]:
            # Use a moderate rcut=4.2 for max_body=5 so quintuplet test stays fast
            rc = 6.0 if max_body < 5 else 4.2
            r_nb, _ = generate_pcmbdf(
                [q_sto, q_nacl], [r_sto, r_nacl], [c_sto, c_nacl],
                max_body=max_body, backend='numba', rcut=rc,
                elem_specific=elem_spec, normalize=False, n_jobs=1)
            r_th, _ = generate_pcmbdf(
                [q_sto, q_nacl], [r_sto, r_nacl], [c_sto, c_nacl],
                max_body=max_body, backend='torch', rcut=rc,
                elem_specific=elem_spec, normalize=False, device='cpu')
            diff = np.max(np.abs(r_nb - r_th))
            print(f"  max_body={max_body}, elem_specific={str(elem_spec):5s}: "
                  f"shape={r_nb.shape}, max|Numba - Torch| = {diff:.2e}")
            assert diff < 1e-11, f"Backend mismatch: {diff}"

    # Batched vs per-structure in PyTorch (both universal and elem_specific)
    q_list = [crystals[k][0] for k in ['Cu', 'Fe', 'NaCl', 'SrTiO3']]
    r_list = [crystals[k][1] for k in ['Cu', 'Fe', 'NaCl', 'SrTiO3']]
    c_list = [crystals[k][2] for k in ['Cu', 'Fe', 'NaCl', 'SrTiO3']]
    for elem_spec in [False, True]:
        per = generate_torch_periodic(
            q_list, r_list, c_list, rcut=6.0, elem_specific=elem_spec, device='cpu')
        bat = generate_mbdf_periodic_batched(
            q_list, r_list, c_list, rcut=6.0, elem_specific=elem_spec, device='cpu')
        max_d = max(
            np.max(np.abs(per[i, :len(q_list[i])].numpy() - bat[i].numpy()))
            for i in range(len(q_list))
        )
        print(f"  Torch batched vs per-struct (elem_specific={str(elem_spec):5s}): max diff = {max_d:.2e}")
        assert max_d < 1e-12


def test_4_autograd_forces_and_stress(crystals):
    print("\n" + "=" * 72)
    print("TEST 4: Differentiable Forces (dE/dR) & Stress (dE/dCell) vs Finite Diff")
    print("=" * 72)

    # Create a sheared, rattled SrTiO3 crystal (non-zero forces and non-zero stress!)
    rng = np.random.RandomState(7)
    q_np, r_base, c_base = crystals['SrTiO3']
    r_np = r_base + rng.normal(0.0, 0.08, size=r_base.shape)
    c_np = c_base + rng.normal(0.0, 0.06, size=c_base.shape)
    # Fixed linear readout weights to form a scalar pseudo-energy E(R, cell)
    w_np = rng.normal(0.0, 1.0, size=(len(q_np), 40))

    eps = 1e-6

    for elem_spec in [False, True]:
        if elem_spec:
            elems = np.unique(q_np)
            rconvs, aconvs, elem_to_idx, meta = get_convolutions_element_specific_torch(
                elems, rcut=5.5, device='cpu')
            elem_idx_t = torch.tensor([elem_to_idx[int(z)] for z in q_np], dtype=torch.long)
        else:
            rconvs, aconvs, meta = get_convs_torch(rcut=5.5, device='cpu')
            elem_idx_t = None

        q_t = torch.tensor(q_np, dtype=torch.float64)
        w_t = torch.tensor(w_np, dtype=torch.float64)

        coords_t = torch.tensor(r_np, dtype=torch.float64, requires_grad=True)
        cell_t = torch.tensor(c_np, dtype=torch.float64, requires_grad=True)

        rep = compute_rep_periodic_differentiable(
            q_t, coords_t, cell_t, (True, True, True),
            rconvs, aconvs, meta, rcut=5.5, n_atm=2.0,
            elem_specific=elem_spec, elem_indices_t=elem_idx_t)
        energy = (rep * w_t).sum()
        energy.backward()

        grad_r_auto = coords_t.grad.numpy().copy()
        grad_c_auto = cell_t.grad.numpy().copy()

        # Central finite differences for coordinates (forces)
        grad_r_fd = np.zeros_like(r_np)
        for a in range(len(q_np)):
            for d in range(3):
                rp = r_np.copy(); rp[a, d] += eps
                rm = r_np.copy(); rm[a, d] -= eps
                with torch.no_grad():
                    ep = (compute_rep_periodic_differentiable(
                        q_t, torch.tensor(rp), torch.tensor(c_np), (True, True, True),
                        rconvs, aconvs, meta, rcut=5.5, n_atm=2.0,
                        elem_specific=elem_spec, elem_indices_t=elem_idx_t) * w_t).sum().item()
                    em = (compute_rep_periodic_differentiable(
                        q_t, torch.tensor(rm), torch.tensor(c_np), (True, True, True),
                        rconvs, aconvs, meta, rcut=5.5, n_atm=2.0,
                        elem_specific=elem_spec, elem_indices_t=elem_idx_t) * w_t).sum().item()
                grad_r_fd[a, d] = (ep - em) / (2.0 * eps)

        # Central finite differences for cell (stress / lattice derivative)
        grad_c_fd = np.zeros_like(c_np)
        for a in range(3):
            for d in range(3):
                cp = c_np.copy(); cp[a, d] += eps
                cm = c_np.copy(); cm[a, d] -= eps
                with torch.no_grad():
                    ep = (compute_rep_periodic_differentiable(
                        q_t, torch.tensor(r_np), torch.tensor(cp), (True, True, True),
                        rconvs, aconvs, meta, rcut=5.5, n_atm=2.0,
                        elem_specific=elem_spec, elem_indices_t=elem_idx_t) * w_t).sum().item()
                    em = (compute_rep_periodic_differentiable(
                        q_t, torch.tensor(r_np), torch.tensor(cm), (True, True, True),
                        rconvs, aconvs, meta, rcut=5.5, n_atm=2.0,
                        elem_specific=elem_spec, elem_indices_t=elem_idx_t) * w_t).sum().item()
                grad_c_fd[a, d] = (ep - em) / (2.0 * eps)

        rel_r = np.linalg.norm(grad_r_auto - grad_r_fd) / np.linalg.norm(grad_r_fd)
        rel_c = np.linalg.norm(grad_c_auto - grad_c_fd) / np.linalg.norm(grad_c_fd)
        # Also verify translational invariance: sum of forces must be ~0!
        net_force = np.linalg.norm(grad_r_auto.sum(axis=0)) / np.linalg.norm(grad_r_auto)
        mode_str = "elem_specific" if elem_spec else "universal"
        print(f"  {mode_str:13s}: rel_err(dE/dR)={rel_r:.2e}, rel_err(dE/dCell)={rel_c:.2e}, "
              f"net_force={net_force:.2e}")
        assert rel_r < 1e-5, f"Force gradient error too large: {rel_r}"
        assert rel_c < 1e-5, f"Cell/stress gradient error too large: {rel_c}"
        assert net_force < 1e-12, f"Translational invariance broken: {net_force}"


def test_5_ml_pooling_and_local_models():
    print("\n" + "=" * 72)
    print("TEST 5: ML Benchmark — Sum vs Mean Pooling, ElementLinear, InducingLocalKRR")
    print("=" * 72)
    from neighbor_list_numba import build_neighbor_data_numba

    rng = np.random.RandomState(123)
    # Diverse chemistries across the periodic table (including transition metals)
    elem_pool = [8, 11, 12, 14, 17, 22, 26, 29, 38]
    elem_offset = {z: rng.uniform(-2.0, 2.0) for z in elem_pool}
    elem_rad = {z: rvdw[z] for z in elem_pool}

    def synthetic_eform_per_atom(q, r, cell):
        """Physically realistic intensive energy/atom (Morse 2b + angular 3b + element offset)."""
        nbr_j, nbr_pos, nbr_rij, nbr_dist, offsets = build_neighbor_data_numba(
            q, r, cell, (True, True, True), 5.5)
        N = len(q)
        e_total = 0.0
        for i in range(N):
            zi = int(q[i])
            e_i = elem_offset[zi]
            s0, s1 = offsets[i], offsets[i + 1]
            for p in range(s0, s1):
                zj = int(q[nbr_j[p]])
                d = nbr_dist[p]
                r0 = 0.72 * (elem_rad[zi] + elem_rad[zj])
                D_e = 0.15 * np.sqrt(zi * zj) / 15.0
                fc = 0.5 * (np.cos(np.pi * d / 5.5) + 1.0)
                x = np.exp(-1.5 * (d - r0))
                e_i += 0.5 * D_e * ((1.0 - x) ** 2 - 1.0) * fc
            # Small 3-body angular stiffness term
            for p in range(s0, s1):
                for qq in range(p + 1, s1):
                    d1, d2 = nbr_dist[p], nbr_dist[qq]
                    if d1 < 3.5 and d2 < 3.5:
                        cos_t = np.dot(nbr_rij[p], nbr_rij[qq]) / (d1 * d2)
                        e_i += 0.03 * (cos_t + 1.0 / 3.0) ** 2 * np.exp(-0.5 * (d1 + d2))
            e_total += e_i
        return e_total / N

    # Build 260 diverse periodic crystals (mix of primitive, conventional, and supercells)
    q_all, r_all, c_all, y_all = [], [], [], []
    templates = [
        # (n_atoms, frac_coords, base_a)
        (2, np.array([[0, 0, 0], [0.5, 0.5, 0.5]]), 3.0),               # BCC / CsCl
        (4, np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]]), 4.0),  # FCC / L12
        (5, np.array([[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]]), 3.9),  # Perovskite
        (8, np.array([[0, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0], [0, 0.5, 0],
                      [0, 0, 0.5], [0.5, 0, 0.5], [0, 0.5, 0.5], [0.5, 0.5, 0.5]]), 5.2),  # Rocksalt
    ]
    for s in range(260):
        n_at, frac, a0 = templates[s % len(templates)]
        scale = a0 * rng.uniform(0.90, 1.12)
        cell = np.diag([scale] * 3) + rng.normal(0.0, 0.04 * scale, size=(3, 3))
        if n_at == 5:
            zA, zB = rng.choice(elem_pool, size=2, replace=False)
            q = np.array([zA, zB, 8, 8, 8], dtype=np.float64)
        elif n_at == 8:
            zA, zB = rng.choice(elem_pool, size=2, replace=False)
            q = np.array([zA, zB, zA, zB, zA, zB, zB, zA], dtype=np.float64)
        elif n_at == 4:
            zA, zB = rng.choice(elem_pool, size=2, replace=True)
            q = np.array([zA, zB, zB, zB], dtype=np.float64)
        else:
            zA, zB = rng.choice(elem_pool, size=2, replace=True)
            q = np.array([zA, zB], dtype=np.float64)
        r = frac @ cell + rng.normal(0.0, 0.06, size=(n_at, 3))
        # Randomly promote 25% of BCC structures to 2x2x2 supercells (16 atoms)
        if n_at == 2 and (s % 4 == 0):
            q, r, cell = make_supercell(q, r, cell, n=2)
        y = synthetic_eform_per_atom(q, r, cell)
        q_all.append(q); r_all.append(r); c_all.append(cell); y_all.append(y)

    y_all = np.array(y_all)
    t0 = time.perf_counter()
    reps = generate_mbdf_periodic(
        q_all, r_all, c_all, rcut=6.0, elem_specific=True, n_jobs=1)
    t_gen = time.perf_counter() - t0
    print(f"  Generated 260 periodic crystals (1-core Numba) in {t_gen:.2f}s ({260/t_gen:.0f} struct/s)")

    tr = np.arange(200)
    te = np.arange(200, 260)

    # Leak-free normalization fit strictly on training split
    norm = ElementNormalizer(mode='mean')
    reps_tr = norm.fit_transform(reps[tr], [q_all[i] for i in tr])
    reps_te = norm.transform(reps[te], [q_all[i] for i in te])
    q_tr = [q_all[i] for i in tr]
    q_te = [q_all[i] for i in te]
    y_tr, y_te = y_all[tr], y_all[te]

    # 1. Global SUM + Linear Ridge (old pooling)
    Xtr_s = pool_representations(reps_tr, q_tr, mode='sum')
    Xte_s = pool_representations(reps_te, q_te, mode='sum')
    sc_s = StandardScaler()
    Xtr_s_sc, Xte_s_sc = sc_s.fit_transform(Xtr_s), sc_s.transform(Xte_s)
    m_lin_sum = Ridge(alpha=1.0).fit(Xtr_s_sc, y_tr)
    mae_lin_sum = mean_absolute_error(y_te, m_lin_sum.predict(Xte_s_sc))

    # 2. Global MEAN + Linear Ridge (supercell-invariant pooling)
    Xtr_m = pool_representations(reps_tr, q_tr, mode='mean')
    Xte_m = pool_representations(reps_te, q_te, mode='mean')
    sc_m = StandardScaler()
    Xtr_m_sc, Xte_m_sc = sc_m.fit_transform(Xtr_m), sc_m.transform(Xte_m)
    m_lin_mean = Ridge(alpha=1.0).fit(Xtr_m_sc, y_tr)
    mae_lin_mean = mean_absolute_error(y_te, m_lin_mean.predict(Xte_m_sc))

    # 3. ElementConditionedLinear (100% linear, element-resolved, supercell-invariant)
    m_elin = ElementConditionedLinear(alpha=1.0, mode='mean').fit(reps_tr, q_tr, y_tr)
    mae_elin = mean_absolute_error(y_te, m_elin.predict(reps_te, q_te))

    # 4. Global SUM + Laplacian KRR (old pooling)
    m_krr_sum = KernelRidge(alpha=1e-3, kernel='laplacian', gamma=0.05).fit(Xtr_s_sc, y_tr)
    mae_krr_sum = mean_absolute_error(y_te, m_krr_sum.predict(Xte_s_sc))

    # 5. Global MEAN + Laplacian KRR
    m_krr_mean = KernelRidge(alpha=1e-3, kernel='laplacian', gamma=0.05).fit(Xtr_m_sc, y_tr)
    mae_krr_mean = mean_absolute_error(y_te, m_krr_mean.predict(Xte_m_sc))

    # 6. InducingLocalKRR (scalable local atomic delta-kernel)
    m_local = InducingLocalKRR(n_inducing=300, gamma=0.03, alpha=1e-3, mode='mean').fit(reps_tr, q_tr, y_tr)
    mae_local = mean_absolute_error(y_te, m_local.predict(reps_te, q_te))

    print(f"  Global SUM  + Linear Ridge:       MAE = {mae_lin_sum:.4f}")
    print(f"  Global MEAN + Linear Ridge:       MAE = {mae_lin_mean:.4f}")
    print(f"  ElementConditionedLinear (mean):  MAE = {mae_elin:.4f}  <-- purely linear!")
    print(f"  Global SUM  + Laplacian KRR:      MAE = {mae_krr_sum:.4f}")
    print(f"  Global MEAN + Laplacian KRR:      MAE = {mae_krr_mean:.4f}")
    print(f"  InducingLocalKRR (M=300, mean):   MAE = {mae_local:.4f}")

    assert mae_elin < mae_lin_mean and mae_elin < mae_lin_sum
    assert mae_local < mae_krr_sum

    # Verify EXACT supercell prediction invariance for mean/ElementLinear/InducingLocalKRR vs SUM
    q_uc, r_uc, c_uc = q_all[200], r_all[200], c_all[200]
    q_sc, r_sc, c_sc = make_supercell(q_uc, r_uc, c_uc, n=2)
    reps_pair = generate_mbdf_periodic(
        [q_uc, q_sc], [r_uc, r_sc], [c_uc, c_sc], rcut=6.0, elem_specific=True, n_jobs=1)
    reps_pair_n = norm.transform(reps_pair, [q_uc, q_sc])

    p_sum = m_krr_sum.predict(sc_s.transform(pool_representations(reps_pair_n, [q_uc, q_sc], 'sum')))
    p_mean = m_krr_mean.predict(sc_m.transform(pool_representations(reps_pair_n, [q_uc, q_sc], 'mean')))
    p_elin = m_elin.predict(reps_pair_n, [q_uc, q_sc])
    p_loc = m_local.predict(reps_pair_n, [q_uc, q_sc])

    print(f"  Supercell prediction |pred(UC) - pred(2x2x2)|:")
    print(f"    Global SUM KRR:           {abs(p_sum[0] - p_sum[1]):.4e}  (BROKEN by sum pooling)")
    print(f"    Global MEAN KRR:          {abs(p_mean[0] - p_mean[1]):.4e}  PASS")
    print(f"    ElementConditionedLinear: {abs(p_elin[0] - p_elin[1]):.4e}  PASS")
    print(f"    InducingLocalKRR:         {abs(p_loc[0] - p_loc[1]):.4e}  PASS")

    assert abs(p_mean[0] - p_mean[1]) < 1e-11
    assert abs(p_elin[0] - p_elin[1]) < 1e-11
    assert abs(p_loc[0] - p_loc[1]) < 1e-11


def test_6_extended_o1_presets(crystals):
    print("\n" + "=" * 72)
    print("TEST 6: Extended O(1) Presets (78-D, 156-D Molecule, 388-D Solid Full)")
    print("=" * 72)
    from pcmbdf import generate_pcmbdf

    q_base, r_base, c_base = crystals['SrTiO3']
    rng = np.random.RandomState(42)
    r_np = r_base + rng.normal(0.0, 0.05, size=r_base.shape)
    c_np = c_base + rng.normal(0.0, 0.04, size=c_base.shape)

    # Random SO(3) rotation + translation
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    r_rot = r_np @ Q.T + np.array([1.7, -2.3, 4.1])
    c_rot = c_np @ Q.T

    # 2x2x2 supercell
    q_sc, r_sc, c_sc = make_supercell(q_np := q_base, r_np, c_np, n=2)

    for preset, pbc_flag, expected_dim in [
        ('core', (True, True, True), 40),
        ('solid_compact', (True, True, True), 78),
        ('solid_full', (True, True, True), 388),
        ('auto', (True, True, True), 388),
        ('molecule_extended', (False, False, False), 156),
        ('auto', (False, False, False), 156),
    ]:
        reps_0, _ = generate_pcmbdf([q_np], [r_np], [c_np], pbc=pbc_flag, preset=preset,
                                    rcut=6.0, normalize=False, n_jobs=1)
        reps_r, _ = generate_pcmbdf([q_np], [r_rot], [c_rot], pbc=pbc_flag, preset=preset,
                                    rcut=6.0, normalize=False, n_jobs=1)
        assert reps_0.shape == (1, len(q_np), expected_dim), f"{preset}: got {reps_0.shape}"
        err_rot = float(np.max(np.abs(reps_0 - reps_r)))
        assert err_rot < 1e-12, f"{preset} SO(3) err = {err_rot}"

        if any(pbc_flag):
            reps_sc, _ = generate_pcmbdf([q_sc], [r_sc], [c_sc], pbc=pbc_flag, preset=preset,
                                         rcut=6.0, normalize=False, n_jobs=1)
            err_sc = float(np.max(np.abs(reps_0[0] - reps_sc[0, :len(q_np)])))
            assert err_sc < 1e-12, f"{preset} supercell err = {err_sc}"
            print(f"  preset={preset:18s} pbc=True  dim={expected_dim:3d}  SO(3)={err_rot:.2e}  supercell={err_sc:.2e}")
        else:
            print(f"  preset={preset:18s} pbc=False dim={expected_dim:3d}  SO(3)={err_rot:.2e}")

        # Verify Numba vs PyTorch exact parity for every preset
        reps_t, _ = generate_pcmbdf([q_np], [r_np], [c_np], pbc=pbc_flag, preset=preset,
                                    backend='torch', rcut=6.0, normalize=False, device='cpu')
        err_nt = float(np.max(np.abs(reps_0 - np.asarray(reps_t))))
        assert err_nt < 1e-12, f"{preset} Numba vs Torch err = {err_nt}"

    # Verify PyTorch autograd forces (dE/dR) & stress (dE/dh) vs finite differences for 78-D & 388-D
    elems = np.unique(q_np)
    rconvs, aconvs, e2i, meta = get_convolutions_element_specific_torch(elems, rcut=5.5, device='cpu')
    e_idx = torch.tensor([e2i[int(z)] for z in q_np], dtype=torch.long)
    q_t = torch.tensor(q_np, dtype=torch.float64)
    eps = 1e-6
    for tag, kw in [
        ('78-D (MS+Ewald)', dict(n_atm_list=(1.0, 3.0), ewald_kspace=True)),
        ('388-D (full solid)', dict(n_atm_list=(1.0, 3.0), ewald_kspace=True,
                                    multi_chem=True, steinhardt=True, two_hop=True)),
    ]:
        r_t = torch.tensor(r_np, dtype=torch.float64, requires_grad=True)
        c_t = torch.tensor(c_np, dtype=torch.float64, requires_grad=True)
        rep = compute_rep_periodic_differentiable(
            q_t, r_t, c_t, (True, True, True), rconvs, aconvs, meta,
            rcut=5.5, elem_specific=True, elem_indices_t=e_idx, **kw)
        w_t = torch.tensor(rng.normal(0.0, 1.0, size=rep.shape), dtype=torch.float64)
        (rep * w_t).sum().backward()
        gr_auto = r_t.grad.numpy().copy()
        gc_auto = c_t.grad.numpy().copy()

        gr_fd = np.zeros_like(r_np)
        for ai in range(len(q_np)):
            for d in range(3):
                rp = r_np.copy(); rp[ai, d] += eps
                rm = r_np.copy(); rm[ai, d] -= eps
                with torch.no_grad():
                    ep = (compute_rep_periodic_differentiable(
                        q_t, torch.tensor(rp), torch.tensor(c_np), (True, True, True),
                        rconvs, aconvs, meta, rcut=5.5, elem_specific=True,
                        elem_indices_t=e_idx, **kw) * w_t).sum().item()
                    em = (compute_rep_periodic_differentiable(
                        q_t, torch.tensor(rm), torch.tensor(c_np), (True, True, True),
                        rconvs, aconvs, meta, rcut=5.5, elem_specific=True,
                        elem_indices_t=e_idx, **kw) * w_t).sum().item()
                gr_fd[ai, d] = (ep - em) / (2.0 * eps)

        gc_fd = np.zeros_like(c_np)
        for ai in range(3):
            for d in range(3):
                cp = c_np.copy(); cp[ai, d] += eps
                cm = c_np.copy(); cm[ai, d] -= eps
                with torch.no_grad():
                    ep = (compute_rep_periodic_differentiable(
                        q_t, torch.tensor(r_np), torch.tensor(cp), (True, True, True),
                        rconvs, aconvs, meta, rcut=5.5, elem_specific=True,
                        elem_indices_t=e_idx, **kw) * w_t).sum().item()
                    em = (compute_rep_periodic_differentiable(
                        q_t, torch.tensor(r_np), torch.tensor(cm), (True, True, True),
                        rconvs, aconvs, meta, rcut=5.5, elem_specific=True,
                        elem_indices_t=e_idx, **kw) * w_t).sum().item()
                gc_fd[ai, d] = (ep - em) / (2.0 * eps)

        rel_r = np.linalg.norm(gr_auto - gr_fd) / np.linalg.norm(gr_fd)
        rel_c = np.linalg.norm(gc_auto - gc_fd) / np.linalg.norm(gc_fd)
        net_f = np.linalg.norm(gr_auto.sum(axis=0)) / np.linalg.norm(gr_auto)
        print(f"  Autograd [{tag:18s}]: rel_err(dE/dR)={rel_r:.2e}  rel_err(dE/dh)={rel_c:.2e}  net_force={net_f:.2e}")
        assert rel_r < 1e-5 and rel_c < 1e-5 and net_f < 1e-12


if __name__ == '__main__':
    crystals = make_test_crystals()
    test_1_rvdw_and_hermite()
    test_2_symmetry_and_supercell(crystals)
    test_3_numba_vs_torch(crystals)
    test_4_autograd_forces_and_stress(crystals)
    test_5_ml_pooling_and_local_models()
    test_6_extended_o1_presets(crystals)
    print("\n" + "=" * 72)
    print("ALL VALIDATION TESTS PASSED!")
    print("=" * 72)
