"""Unit tests for v2-neural modules (SmoothHermiteDensityCMBDF, PairCMBDFEdgeGatedGNN)."""

import numpy as np
import torch
from ase.neighborlist import primitive_neighbor_list

from cMBDF.equivariant_density import SmoothHermiteDensityCMBDF, EquivariantDensityPotential
from cMBDF.pair_edge_gnn import EdgeGatedTwoHopNet, PairCMBDFEdgeGatedGNN


def test_equivariant_density_symmetry_and_autograd():
    a = 3.905
    cell_np = np.array([[a, 0.15, 0.0], [0.05, a, 0.10], [0.0, 0.08, a]], dtype=np.float64)
    z_np = np.array([38, 22, 8, 8, 8], dtype=np.int64)
    frac = np.array([
        [0.01, -0.02, 0.0], [0.52, 0.49, 0.51], [0.50, 0.51, 0.02],
        [0.48, 0.01, 0.50], [0.00, 0.49, 0.48],
    ])
    pos_np = frac @ cell_np
    i, j, S = primitive_neighbor_list("ijS", (True, True, True), cell_np, pos_np, 6.0, self_interaction=False)

    layer = SmoothHermiteDensityCMBDF(rcut=6.0, n_centers=6, dtype=torch.float64)
    z_t = torch.tensor(z_np, dtype=torch.long)
    p_t = torch.tensor(pos_np, dtype=torch.float64)
    c_t = torch.tensor(cell_np, dtype=torch.float64)
    ei, ej, es = torch.tensor(i, dtype=torch.long), torch.tensor(j, dtype=torch.long), torch.tensor(S, dtype=torch.float64)
    s0, v0, _ = layer(z_t, p_t, c_t, ei, ej, es)

    # SO(3) rotation + translation
    Q, _ = np.linalg.qr(np.random.default_rng(7).normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    pos_r = pos_np @ Q.T + np.array([2.1, -1.3, 4.7])
    cell_r = cell_np @ Q.T
    ir, jr, Sr = primitive_neighbor_list("ijS", (True, True, True), cell_r, pos_r, 6.0, self_interaction=False)
    sr, vr, _ = layer(
        z_t, torch.tensor(pos_r), torch.tensor(cell_r),
        torch.tensor(ir, dtype=torch.long), torch.tensor(jr, dtype=torch.long), torch.tensor(Sr, dtype=torch.float64),
    )
    v0_rot = torch.einsum("ij,nkj->nki", torch.tensor(Q, dtype=torch.float64), v0)
    assert float(torch.max(torch.abs(s0 - sr))) < 1e-12
    assert float(torch.max(torch.abs(v0_rot - vr))) < 1e-12

    # Autograd force FD check
    pot = EquivariantDensityPotential(rcut=6.0, n_centers=6, hidden=32, dtype=torch.float64)
    pg = p_t.clone().requires_grad_(True)
    e0 = pot(z_t, pg, c_t, ei, ej, es)
    gp = torch.autograd.grad(e0, pg)[0]
    eps = 1e-6
    fd = torch.zeros_like(gp)
    for a_i in range(5):
        for c_i in range(3):
            pp = p_t.clone(); pp[a_i, c_i] += eps
            pm = p_t.clone(); pm[a_i, c_i] -= eps
            fd[a_i, c_i] = (pot(z_t, pp, c_t, ei, ej, es) - pot(z_t, pm, c_t, ei, ej, es)) / (2 * eps)
    assert float(torch.max(torch.abs(gp - fd))) < 1e-8


def test_pair_edge_gnn_forward():
    N, E = 10, 48
    x = torch.randn(N, 194)
    pt_raw = torch.abs(torch.randn(N, 12)) + 0.1
    pt_std = torch.randn(N, 12)
    sids = torch.tensor([0] * 5 + [1] * 5, dtype=torch.long)
    src = torch.randint(0, N, (E,))
    dst = torch.randint(0, N, (E,))
    dist = torch.rand(E) * 5.0 + 1.2

    m1 = EdgeGatedTwoHopNet(194, 12, hidden=64)
    m2 = PairCMBDFEdgeGatedGNN(194, 12, hidden=64, n_layers=2)
    o1 = m1(x, pt_std, sids, src, dst, dist, 2)
    o2 = m2(x, pt_raw, pt_std, sids, src, dst, dist, 2)
    assert o1.shape == (2,) and o2.shape == (2,)
    print("All periodic-cmbdf v2-neural unit tests PASSED.")


if __name__ == "__main__":
    test_equivariant_density_symmetry_and_autograd()
    test_pair_edge_gnn_forward()
