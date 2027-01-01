"""
O(N * n_nbr), O(1)-species, E(3)-equivariant smooth Hermite density-trick
p-cMBDF layers for periodic molecular dynamics and interatomic potentials.

Eliminates the explicit O(N * n_nbr^2) three-body triplet loop by projecting
C^2-damped Hermite Gaussian radial derivatives (orders H_0, H_1, H_2) weighted
by continuous physical chemistry {1, sqrt(Z_i Z_j), chi_j - chi_i, sqrt(v_i v_j)}
onto singularity-free real spherical harmonics Y_{lm} (l = 0..4), yielding:
  - L = 0 C^infinity squared power spectra (zero cusp at centrosymmetric sites)
  - L = 1 equivariant Cartesian 3-vectors
  - L = 2 equivariant traceless symmetric 5-tensors
"""

import math
import torch
import torch.nn as nn

from .cMBDF_periodic import pauling_en
from .cMBDF_upgrades import valence_electrons


def real_spherical_harmonics_01234(u: torch.Tensor):
    """
    Singularity-free real orthonormal spherical harmonics Y_{lm}(u) for l = 0..4
    evaluated directly from unit displacement vectors u = (x, y, z) [E, 3].
    """
    x, y, z = u[:, 0], u[:, 1], u[:, 2]
    x2, y2, z2 = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z

    Y0 = torch.full((u.shape[0], 1), 0.5 / math.sqrt(math.pi), dtype=u.dtype, device=u.device)

    c1 = math.sqrt(3.0 / (4.0 * math.pi))
    Y1 = torch.stack([c1 * y, c1 * z, c1 * x], dim=1)

    c2 = math.sqrt(15.0 / (4.0 * math.pi))
    Y2 = torch.stack([
        c2 * xy,
        c2 * yz,
        math.sqrt(5.0 / (16.0 * math.pi)) * (3.0 * z2 - 1.0),
        c2 * xz,
        0.5 * c2 * (x2 - y2),
    ], dim=1)

    Y3 = torch.stack([
        math.sqrt(35.0 / (32.0 * math.pi)) * y * (3.0 * x2 - y2),
        math.sqrt(105.0 / (4.0 * math.pi)) * xy * z,
        math.sqrt(21.0 / (32.0 * math.pi)) * y * (5.0 * z2 - 1.0),
        math.sqrt(7.0 / (16.0 * math.pi)) * z * (5.0 * z2 - 3.0),
        math.sqrt(21.0 / (32.0 * math.pi)) * x * (5.0 * z2 - 1.0),
        math.sqrt(105.0 / (16.0 * math.pi)) * (x2 - y2) * z,
        math.sqrt(35.0 / (32.0 * math.pi)) * x * (x2 - 3.0 * y2),
    ], dim=1)

    Y4 = torch.stack([
        0.75 * math.sqrt(35.0 / math.pi) * xy * (x2 - y2),
        0.75 * math.sqrt(35.0 / (2.0 * math.pi)) * yz * (3.0 * x2 - y2),
        0.75 * math.sqrt(5.0 / math.pi) * xy * (7.0 * z2 - 1.0),
        0.75 * math.sqrt(5.0 / (2.0 * math.pi)) * yz * (7.0 * z2 - 3.0),
        (3.0 / 16.0) * math.sqrt(1.0 / math.pi) * (35.0 * z2 * z2 - 30.0 * z2 + 3.0),
        0.75 * math.sqrt(5.0 / (2.0 * math.pi)) * xz * (7.0 * z2 - 3.0),
        (3.0 / 8.0) * math.sqrt(5.0 / math.pi) * (x2 - y2) * (7.0 * z2 - 1.0),
        0.75 * math.sqrt(35.0 / (2.0 * math.pi)) * xz * (x2 - 3.0 * y2),
        (3.0 / 16.0) * math.sqrt(35.0 / math.pi) * (x2 * (x2 - 3.0 * y2) - y2 * (3.0 * x2 - y2)),
    ], dim=1)

    return {0: Y0, 1: Y1, 2: Y2, 3: Y3, 4: Y4}


class SmoothHermiteDensityCMBDF(nn.Module):
    """
    O(N * n_nbr), O(1)-species, E(3)-equivariant density-trick p-cMBDF layer.

    Returns:
        scalar_inv: (N, 5*K + 2*(K-1)) C^infinity rotational invariants (L=0)
        vec_l1:     (N, K, 3) equivariant Cartesian 3-vectors (L=1)
        tens_l2:    (N, K, 5) equivariant rank-2 harmonic tensors (L=2)
    """

    def __init__(self, rcut: float = 6.0, n_centers: int = 6,
                 learnable_radial: bool = True, dtype=torch.float64):
        super().__init__()
        self.rcut = float(rcut)
        self.n_centers = int(n_centers)
        self.n_radial = 3 * self.n_centers
        self.n_chem = 4
        self.K = self.n_chem * self.n_radial
        self.scalar_dim = 5 * self.K + 2 * (self.K - 1)

        centers = torch.linspace(1.6, rcut - 0.6, n_centers, dtype=dtype)
        widths = torch.full((n_centers,), 0.70, dtype=dtype)
        if learnable_radial:
            self.centers = nn.Parameter(centers)
            self.log_widths = nn.Parameter(torch.log(widths))
        else:
            self.register_buffer("centers", centers)
            self.register_buffer("log_widths", torch.log(widths))

        self.register_buffer("pauling_t", torch.tensor(pauling_en, dtype=dtype))
        self.register_buffer("val_t", torch.tensor(valence_electrons, dtype=dtype))

    def forward(self, charges, pos, cell, edge_i, edge_j, edge_shifts):
        N = pos.shape[0]
        rij = pos[edge_j] - pos[edge_i] + edge_shifts.to(pos.dtype) @ cell
        dist = torch.linalg.norm(rij, dim=1).clamp(min=1e-12)
        u = rij / dist.unsqueeze(1)

        in_cut = (dist < self.rcut).to(pos.dtype)
        x_c = (dist / self.rcut).clamp(max=1.0)
        fcut = (1.0 - 10.0 * x_c ** 3 + 15.0 * x_c ** 4 - 6.0 * x_c ** 5) * in_cut

        w_r = torch.exp(self.log_widths)
        u_r = (dist.unsqueeze(1) - self.centers.unsqueeze(0)) / w_r.unsqueeze(0)
        g0 = torch.exp(-0.5 * u_r * u_r)
        rad = torch.cat([g0, -u_r * g0, 0.5 * (u_r * u_r - 1.0) * g0], dim=1) * fcut.unsqueeze(1)

        zi = charges[edge_i].to(pos.dtype)
        zj = charges[edge_j].to(pos.dtype)
        z_i = charges[edge_i].long().clamp(0, 100)
        z_j = charges[edge_j].long().clamp(0, 100)
        ci, cj = self.pauling_t[z_i], self.pauling_t[z_j]
        vi, vj = self.val_t[z_i], self.val_t[z_j]

        w_chem = torch.stack([
            torch.ones_like(zi),
            torch.sqrt(zi * zj) / 20.0,
            (cj - ci) / 2.0,
            torch.sqrt(vi * vj) / 6.0,
        ], dim=1)

        B_edge = (w_chem.unsqueeze(2) * rad.unsqueeze(1)).reshape(edge_i.shape[0], -1)
        Y = real_spherical_harmonics_01234(u)

        inv_blocks = []
        vec_l1 = None
        tens_l2 = None
        for l in (0, 1, 2, 3, 4):
            A_l = torch.zeros((N, self.K, 2 * l + 1), dtype=pos.dtype, device=pos.device)
            A_l.index_add_(0, edge_i, B_edge.unsqueeze(2) * Y[l].unsqueeze(1))
            if l == 0:
                inv_blocks.append(A_l.squeeze(2))
            else:
                inv_blocks.append((A_l * A_l).sum(dim=2))
                if l == 1:
                    vec_l1 = torch.stack([A_l[:, :, 2], A_l[:, :, 0], A_l[:, :, 1]], dim=2)
                    inv_blocks.append((vec_l1[:, :-1, :] * vec_l1[:, 1:, :]).sum(dim=2))
                elif l == 2:
                    tens_l2 = A_l
                    inv_blocks.append((A_l[:, :-1, :] * A_l[:, 1:, :]).sum(dim=2))

        return torch.cat(inv_blocks, dim=1), vec_l1, tens_l2


class EquivariantDensityPotential(nn.Module):
    """
    Two-hop O(N * n_nbr), O(1)-species equivariant interatomic potential built on
    SmoothHermiteDensityCMBDF with zero discrete element-ID embeddings.
    """

    def __init__(self, rcut: float = 6.0, n_centers: int = 6,
                 hidden: int = 96, n_vec_proj: int = 24, dtype=torch.float64):
        super().__init__()
        self.desc = SmoothHermiteDensityCMBDF(
            rcut=rcut, n_centers=n_centers, learnable_radial=True, dtype=dtype
        )
        self.rcut = float(rcut)
        self.vec_proj = nn.Linear(self.desc.K, n_vec_proj, bias=False, dtype=dtype)
        self.node_enc = nn.Sequential(
            nn.Linear(self.desc.scalar_dim + 2 * n_vec_proj, hidden, dtype=dtype),
            nn.SiLU(),
            nn.Linear(hidden, hidden, dtype=dtype),
            nn.SiLU(),
        )
        self.readout = nn.Sequential(
            nn.Linear(2 * hidden, hidden, dtype=dtype),
            nn.SiLU(),
            nn.Linear(hidden, 1, dtype=dtype),
        )

    def forward(self, charges, pos, cell, edge_i, edge_j, edge_shifts):
        s_inv, vec_l1, _ = self.desc(charges, pos, cell, edge_i, edge_j, edge_shifts)
        v = torch.einsum("nkd,mk->nmd", vec_l1, self.vec_proj.weight)

        rij = pos[edge_j] - pos[edge_i] + edge_shifts.to(pos.dtype) @ cell
        dist = torch.linalg.norm(rij, dim=1).clamp(min=1e-12)
        u = rij / dist.unsqueeze(1)
        x_c = (dist / self.rcut).clamp(max=1.0)
        fcut = (1.0 - 10.0 * x_c ** 3 + 15.0 * x_c ** 4 - 6.0 * x_c ** 5) * (dist < self.rcut).to(pos.dtype)

        dot_vv = (v[edge_i] * v[edge_j]).sum(dim=2) * fcut.unsqueeze(1)
        dot_vu = (v[edge_j] * u.unsqueeze(1)).sum(dim=2) * fcut.unsqueeze(1)
        v_msg = torch.zeros((pos.shape[0], 2 * v.shape[1]), dtype=pos.dtype, device=pos.device)
        v_msg.index_add_(0, edge_i, torch.cat([dot_vv, dot_vu], dim=1))

        h = self.node_enc(torch.cat([s_inv, v_msg], dim=1))
        h_agg = torch.zeros_like(h)
        w_agg = torch.zeros((pos.shape[0], 1), dtype=pos.dtype, device=pos.device)
        h_agg.index_add_(0, edge_i, h[edge_j] * fcut.unsqueeze(1))
        w_agg.index_add_(0, edge_i, fcut.unsqueeze(1))
        h_nbr = h_agg / w_agg.clamp(min=1e-6)
        return self.readout(torch.cat([h, h_nbr], dim=1)).squeeze(-1).sum()
