# p-cMBDF

Periodic convolutional Many-Body Distribution Functionals (`p-cMBDF`): a compact, physics-based atomic representation for solid-state and molecular machine learning.

`p-cMBDF` extends [cMBDF](https://doi.org/10.1073/pnas.2415662122) to periodic systems (bulk crystals, defects, surfaces, and interfaces) while preserving **$\mathcal{O}(1)$ dimensionality with respect to chemical species** across the entire periodic table:
- **40-D core** (`preset="core"`): standard periodic 2+3-body convolutions (also fully differentiable in PyTorch for atomic forces and lattice stresses).
- **78-D compact solid** (`preset="solid_compact"`): adds multi-scale 3-body damping and reciprocal-space Ewald electrostatics.
- **156-D extended molecule** (`preset="molecule_extended"`): 40-D core + multi-channel electronegativity/valence weighting + smooth Steinhardt $Q_l/W_l$ invariants (default for `preset="auto"` when `pbc=False`).
- **388-D full solid** (`preset="solid_full"`): 78-D + multi-channel electronegativity/valence weighting + Steinhardt $Q_l/W_l$ + fixed 1-step two-hop neighborhood pooling (default for `preset="auto"` when `pbc=True`).

![Chemical species scaling](figures/fig1_scaling_cost.png)

## Features

- **Constant $\mathcal{O}(1)$ species dimensionality:** 40-D, 78-D, 156-D, or 388-D per atom regardless of whether a dataset spans two elements or all 84+ elements (74x smaller than compressed SOAP and 2,369x smaller than full SOAP even at 388-D).
- **Periodic neighbor lists (Numba):** Fast image-cell enumeration (`cMBDF/neighbor_list_numba.py`) supporting arbitrary triclinic cells, unwrapped coordinates, and integer lattice shifts.
- **Smooth cutoffs & numerical precision:** Cosine cutoff on two- and three-body terms, linear interpolation on FFT-precomputed convolution grids, and `atan2` bond angles give crystal symmetry and supercell invariance to $\le 3.9 \times 10^{-14}$.
- **Element-specific radial basis:** Complete Alvarez/Bondi van der Waals radii ($Z=1\text{--}100$) with physically scaled Gaussian widths $a_1(Z) \propto r_{\text{vdW}}(Z)^{-2}$ and exact Hermite derivative kernels.
- **Optional $\mathcal{O}(1)$-species extensions (`cMBDF/cMBDF_upgrades.py`):**
  - Multi-scale three-body ATM damping (`n_atm_list=(1.0, 3.0)`).
  - Reciprocal-space Ewald features (`ewald_kspace=True`) encoding long-range nuclear-charge and charge-neutral electronegativity ($\Delta\chi_j = \chi_j - \bar{\chi}$) potentials and local electric field norms.
  - Multi-channel chemical weighting (`multi_chem=True`, +80-D) folding geometric-mean electronegativity, signed polar difference $(\chi_j - \chi_i)$, and periodic-table valence electron count into the precomputed convolutions.
  - Smooth Steinhardt crystal-field invariants (`steinhardt=True`, +36-D): $Q_2, Q_3, Q_4, Q_6$ and 4-body bispectrum $W_2, W_4$ across two radial shells and three $\mathcal{O}(1)$ weightings.
  - Fixed 1-step two-hop neighborhood pooling (`two_hop=True`), extending the local receptive field without learned message-passing weights.
  - Four-body solid-angle and five-body out-of-plane invariants (`max_body=4` or `5`).
- **Differentiable PyTorch backend (40-D through 388-D, plus 4/5-body):** Vectorized CPU/GPU evaluation (`cMBDF/cMBDF_periodic_torch.py`) matching Numba to $\le 1.1 \times 10^{-14}$ across all presets, supporting automatic differentiation for atomic forces ($\partial E/\partial\mathbf{R}$) and lattice stress ($\partial E/\partial\mathbf{h}$) through core convolutions, reciprocal Ewald sums, pole-free Steinhardt $Q_l/W_l$ invariants, and fixed two-hop pooling.
- **Supercell-invariant modeling utilities (`cMBDF/pcmbdf_models.py`):** Per-element normalization (`ElementNormalizer`), mean pooling (`pool_representations`), element-conditioned linear ridge (`ElementConditionedLinear`), and inducing-point local atomic KRR (`InducingLocalKRR`).

## Installation

```bash
git clone https://github.com/albdprice/periodic-cmbdf.git
cd periodic-cmbdf
pip install -e .          # core Numba/CPU dependencies
# pip install -e ".[all]" # also install PyTorch, ASE, and Matplotlib
```

## Quickstart

### ASE / pymatgen / scikit-learn interface (`PCMBDFFeaturizer`)

```python
from ase.build import bulk
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from cMBDF import PCMBDFFeaturizer

crystals = [bulk("Si", "diamond", a=5.43), bulk("Cu", "fcc", a=3.615), bulk("Fe", "bcc", a=2.866)]
featurizer = PCMBDFFeaturizer(preset="solid_full", pooling="mean")
X = featurizer.fit_transform(crystals)  # shape: (3, 388), supercell-invariant

pipe = make_pipeline(PCMBDFFeaturizer(preset="solid_compact", pooling="mean"), Ridge(alpha=1.0))
```

See [`examples/quickstart_pcmbdf.ipynb`](examples/quickstart_pcmbdf.ipynb) for a complete walkthrough covering ASE crystals, supercell-invariant regression, differentiable forces/stresses, and isolated molecules.

### Presets and optional extensions (`generate_pcmbdf`)

```python
import numpy as np
from cMBDF import generate_pcmbdf

# Diamond Si conventional cell (8 atoms)
a = 5.43
charges = np.array([14.0] * 8)
coords = np.array([
    [0, 0, 0], [a/4, a/4, a/4], [a/2, a/2, 0], [3*a/4, 3*a/4, a/4],
    [a/2, 0, a/2], [3*a/4, a/4, 3*a/4], [0, a/2, a/2], [a/4, 3*a/4, 3*a/4],
])
cell = np.diag([a, a, a])

# 40-D core periodic representation (default)
reps_40, _ = generate_pcmbdf([charges], [coords], [cell], pbc=(True, True, True), normalize=False)

# 78-D compact solid (multi-scale 3-body + reciprocal Ewald)
reps_78, _ = generate_pcmbdf([charges], [coords], [cell], preset="solid_compact", normalize=False)

# 388-D full solid (78-D + multi-chem + Steinhardt + fixed 2-hop; also selected by preset="auto" with pbc=True)
reps_388, _ = generate_pcmbdf([charges], [coords], [cell], preset="solid_full", normalize=False)

# 156-D extended molecular representation (40-D + multi-chem + Steinhardt; selected by preset="auto" with pbc=False)
reps_mol, _ = generate_pcmbdf(
    [charges], [coords], [cell], pbc=(False, False, False),
    preset="molecule_extended", rcut=10.0, normalize=False,
)
```

Every extension block can also be toggled individually via `generate_mbdf_periodic(..., n_atm_list=(1.0, 3.0), ewald_kspace=True, multi_chem=True, steinhardt=True, two_hop=True)`.

### Differentiable atomic forces and lattice stress (PyTorch)

```python
import torch
from cMBDF.cMBDF_periodic_torch import (
    get_convolutions_element_specific_torch,
    compute_rep_periodic_differentiable,
)

elems = np.unique(charges)
rconvs, aconvs, elem_to_idx, meta = get_convolutions_element_specific_torch(
    elems, rcut=6.0, device="cpu",
)
q_t = torch.tensor(charges, dtype=torch.float64)
r_t = torch.tensor(coords, dtype=torch.float64, requires_grad=True)
c_t = torch.tensor(cell, dtype=torch.float64, requires_grad=True)
e_idx = torch.tensor([elem_to_idx[int(z)] for z in charges], dtype=torch.long)

rep = compute_rep_periodic_differentiable(
    q_t, r_t, c_t, (True, True, True), rconvs, aconvs, meta,
    rcut=6.0, elem_specific=True, elem_indices_t=e_idx,
)
energy = rep.sum()
energy.backward()
forces = -r_t.grad      # dE/dR
cell_grad = c_t.grad    # dE/dh (for virial/stress)
```

### Neural architectures (`v2-neural`: `PairCMBDFEdgeGatedGNN` & `EquivariantDensityPotential`)

On branch `v2-neural`, `cMBDF/pair_edge_gnn.py` and `cMBDF/equivariant_density.py` expose differentiable $\mathcal{O}(1)$-species neural building blocks with zero discrete element embeddings:

```python
from cMBDF.pair_edge_gnn import EdgeGatedTwoHopNet, PairCMBDFEdgeGatedGNN
from cMBDF.equivariant_density import SmoothHermiteDensityCMBDF, EquivariantDensityPotential

# 1. Crystal property prediction with unsummed pair-cMBDF edges (zero line graphs, zero element IDs)
gnn = PairCMBDFEdgeGatedGNN(node_dim=194, pt_dim=12, hidden=192, n_layers=3)

# 2. O(N n_nbr) smooth Hermite density-trick equivariant potential for periodic MD (zero triplet loop)
mlip = EquivariantDensityPotential(rcut=6.0, n_centers=6, hidden=64)
```

**`v2-neural` headline benchmarks (zero discrete element IDs):**
- **Official 5-fold Matbench CV (`PairCMBDFEdgeGatedGNN`, 724k params, beats CGCNN on 5/5 tasks and MODNet on 4/5):** `phonons = 34.13 ± 3.02 cm⁻¹`, `dielectric = 0.2935 ± 0.0641`, `perovskites = 0.0444 ± 0.0017 eV/u.c.`, `mp_gap = 0.2133 ± 0.0042 eV`, `mp_e_form = 0.0280 ± 0.0004 eV/atom`.
- **Component ablation (fold-0, matched `H=192, L=3`):** Layer-0 194-D p-cMBDF drives a `-9.2%` reduction on 84-element `mp_e_form` (`0.03034 → 0.02755 eV/atom`), while continuous-PT + pair-cMBDF edges reach `0.03648 eV/u.c.` on fixed-topology `perovskites`.
- **Real-DFT equivariant density-trick MLIP (`101.4k` params, zero triplet loop, zero discrete IDs):** `MAPbI3` (`0.907 meV/atom`, `37.97 meV/Å`, $R^2=0.9958$), `H2O_RPBE-D3` (`1.572 meV/atom`, `89.35 meV/Å`, matching discrete-$Z$ `89.52 meV/Å`), and 23–32% lower zero-shot unseen-element force error (`Cu`, `V`) on a 5-element Cantor HEA.
- Compiled manuscript for `v2-neural`: [`paper/pcmbdf_neural_preprint.pdf`](paper/pcmbdf_neural_preprint.pdf).

![Pair-cMBDF 5-fold Matbench sweep](figures/v2_neural/fig1_matbench_sweep.png)
![Equivariant density-trick MD and HEA unseen-element transfer](figures/v2_neural/fig3_equiv_density_md.png)

### Supercell-invariant regression

For intensive crystal properties, fit per-element normalization and atomic-additive models within each training fold:

```python
from cMBDF import ElementNormalizer, ElementConditionedLinear, InducingLocalKRR

norm = ElementNormalizer(mode="mean")
reps_tr = norm.fit_transform(reps[train_idx], charges_train)
reps_te = norm.transform(reps[test_idx], charges_test)

# Closed-form element-conditioned linear ridge
lin = ElementConditionedLinear(alpha=1.0, mode="mean").fit(reps_tr, charges_train, y_train)
pred_lin = lin.predict(reps_te, charges_test)

# Inducing-point local atomic KRR
krr = InducingLocalKRR(n_inducing=2000, gamma=0.05, alpha=1e-3, mode="mean")
krr.fit(reps_tr, charges_train, y_train)
pred_krr = krr.predict(reps_te, charges_test)
```

## Benchmarks

Official full-dataset five-fold cross-validation across five Matbench tasks (no atom-count filtering; normalization and hyperparameters fitted within each training fold):

| Task ($N$, unit) | Dummy | `elem_linear` (40d / 78d / 158d) | Local KRR (40d / 78d) | Deep Sets MLP (40d / 78d) | Deep Sets MLP (158d / **388d**, 58k–87.5k params) | Leaderboard Refs (RF-SCM / MODNet / CGCNN / ALIGNN) |
|---|---:|---:|---:|---:|---:|---|
| `phonons` (1,265, 1/cm) | 323.98 | 85.00 / — / — | 70.99 / 70.24 | 50.34 / 51.07 | 46.03 / **37.18** | 67.63 / 34.28 / 57.76 / 29.54 |
| `dielectric` (4,764, unitless) | 0.8088 | 0.5245 / — / — | 0.5397 / 0.5209 | 0.2945 / 0.2809 | **0.2775** / 0.2852 | 0.4234 / 0.2711 / 0.5988 / 0.3449 |
| `perovskites` (18,928, eV/u.c.) | 0.5660 | 0.1007 / 0.0876 / 0.0786 | 0.1048 / 0.0913 | 0.0908 / 0.0723 | 0.0678 / **0.0526** | 0.1990 / 0.0908 / 0.0452 / 0.0288 |
| `mp_gap` (106,113, eV) | 1.3272 | 0.5597 / 0.5066 / 0.4825 | 0.5091 / 0.4610 | 0.3743 / 0.3325 | 0.3232 / **0.2900** | 0.3460 / 0.2199 / 0.2972 / 0.1861 |
| `mp_e_form` (132,752, eV/atom) | 1.0059 | 0.0878 / 0.0657 / 0.0574 | 0.0831 / 0.0749 | 0.0506 / 0.0415 | 0.0369 / **0.0332** | 0.1160 / 0.0448 / 0.0337 / 0.0215 |

- **Unseen-element generalization (`mp_e_form`, 6 held-out elements, 26,915 test crystals):** Frozen 388-D p-cMBDF reaches **0.121 eV/atom** alone (no element IDs and no appended atomic properties) and **0.096 eV/atom** with continuous periodic-table properties, versus 0.361 eV/atom for discrete one-hot embeddings (mean fallback) and 0.450 eV/atom for atomic properties alone.
- **QM9 molecular atomization energies (`pbc=False`, local $\delta$-Laplacian KRR, $N=8{,}000$):** 1.164 kcal/mol (40-D core) $\to$ 1.073 (76-D Steinhardt) $\to$ 1.007 (120-D multi-chem) $\to$ **0.979 kcal/mol** (156-D extended).

![Matbench summary and accuracy-complexity trade-offs](figures/fig4_matbench_pareto.png)
![Learning curves across four Matbench tasks](figures/fig2_learning_curves.png)

## Preprint

The compiled manuscript is included at [`paper/p_cmbdf_preprint.pdf`](paper/p_cmbdf_preprint.pdf).

## Repository Layout

- `cMBDF/`: core Numba and PyTorch p-cMBDF implementations, optional $\mathcal{O}(1)$ extensions, scikit-learn `PCMBDFFeaturizer`, and modeling utilities
- `examples/`: quickstart notebook (`quickstart_pcmbdf.ipynb`)
- `tests/`: symmetry, supercell, preset, defect/surface, and autograd force/stress validation suites
- `benchmarks/`: Matbench, learning-curve, ablation, OOD, and figure-generation scripts
- `results_odin/`, `results_v2/`, `results_v3/`, `results_v4/`: verified JSON benchmark records
- `figures/`: publication figures from the preprint
- `paper/p_cmbdf_preprint.pdf`: compiled preprint PDF

## Running Tests

```bash
python tests/test_pcmbdf_improvements.py
python tests/test_periodic.py
python tests/test_pcmbdf.py
python tests/test_defects_surfaces.py
```

## License

MIT License (see [`LICENSE`](LICENSE)).

## References

If you use this code, please cite the original cMBDF and MBDF works:

1. D. Khan and O. A. von Lilienfeld, *Generalized convolutional many-body distribution functional representations*, Proc. Natl. Acad. Sci. U.S.A. **122** (41), e2415662122 (2025). https://doi.org/10.1073/pnas.2415662122
2. D. Khan, S. Heinen, and O. A. von Lilienfeld, *Kernel based quantum machine learning at record rate: Many-body distribution functionals as compact representations*, J. Chem. Phys. **159**, 034106 (2023). https://doi.org/10.1063/5.0152215
