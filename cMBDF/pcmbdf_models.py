"""
Supercell-invariant, leak-free ML models and pooling utilities for p-cMBDF.

Addresses two core limitations of naive global-sum KRR on periodic solids:
1. Intensive targets (eV/atom, band gap, dielectric, bulk modulus) require
   per-atom averaging (mean pooling) rather than summing so that supercells
   and primitive cells produce identical predictions.
2. Pooling normalized atomic features across different elements erases
   elemental identity and forces a single set of slopes across all 84 species.
   ElementConditionedLinear and InducingLocalKRR preserve per-element atomic
   energy decompositions while keeping O(1) per-atom descriptor dimensionality
   and scaling linearly with dataset size.
"""

import numpy as np
from scipy.spatial.distance import cdist
from cMBDF_periodic import normalize_per_element, apply_normalization


def pool_representations(reps, charges_list, mode='mean'):
    """
    Pool per-atom representations into per-structure global vectors.

    Args:
        reps: (n_structures, pad, n_features) padded array, or list of (n_i, d) arrays
        charges_list: list of nuclear-charge arrays (used for true atom counts)
        mode: 'mean' (supercell-invariant; default for intensive targets like eV/atom)
              or 'sum' (for extensive total-energy targets)

    Returns:
        (n_structures, n_features) array
    """
    if mode not in ('mean', 'sum'):
        raise ValueError("mode must be 'mean' or 'sum', got %r" % (mode,))

    n_struct = len(charges_list)
    n_feat = reps[0].shape[-1]
    out = np.zeros((n_struct, n_feat), dtype=np.float64)

    for i in range(n_struct):
        n_at = len(charges_list[i])
        if n_at == 0:
            continue
        atom_reps = reps[i][:n_at]
        if mode == 'mean':
            out[i] = atom_reps.mean(axis=0)
        else:
            out[i] = atom_reps.sum(axis=0)

    return out


class ElementNormalizer:
    """
    Leak-free per-element feature normalizer with fit/transform semantics.
    Always fit strictly on the training split, then transform train/val/test.
    """

    def __init__(self, mode='mean'):
        self.mode = mode
        self.norm_factors_ = None

    def fit(self, reps, charges_list):
        _, self.norm_factors_ = normalize_per_element(reps, charges_list, mode=self.mode)
        return self

    def transform(self, reps, charges_list):
        if self.norm_factors_ is None:
            raise RuntimeError("ElementNormalizer must be fit before transform.")
        return apply_normalization(reps, charges_list, self.norm_factors_)

    def fit_transform(self, reps, charges_list):
        reps_norm, self.norm_factors_ = normalize_per_element(
            reps, charges_list, mode=self.mode)
        return reps_norm


class ElementConditionedLinear:
    """
    Closed-form element-conditioned linear ridge model:

        y_pred(S) = (1 / N_S) * sum_{i in S} (w_{Z_i} . x_{S,i} + b_{Z_i})   [mode='mean']
        y_pred(S) =             sum_{i in S} (w_{Z_i} . x_{S,i} + b_{Z_i})   [mode='sum']

    Properties:
    - 100% linear & convex (closed-form ridge solve).
    - Exact supercell invariance in 'mean' mode.
    - Gives each chemical element Z its own reference offset b_Z and linear
      sensitivity w_Z without expanding the per-atom descriptor dimensionality.
    """

    def __init__(self, alpha=1e-2, mode='mean', standardize=True):
        self.alpha = alpha
        self.mode = mode
        self.standardize = standardize
        self.elems_ = None
        self.elem_to_idx_ = None
        self.feat_mean_ = None
        self.feat_std_ = None
        self.weights_ = None
        self.n_feat_ = None

    def _build_design_matrix(self, reps, charges_list):
        n_struct = len(charges_list)
        n_elems = len(self.elems_)
        block = self.n_feat_ + 1  # feature weights + per-element bias
        X = np.zeros((n_struct, n_elems * block), dtype=np.float64)

        for s in range(n_struct):
            q = charges_list[s]
            n_at = len(q)
            if n_at == 0:
                continue
            scale = 1.0 / n_at if self.mode == 'mean' else 1.0
            atom_reps = reps[s][:n_at]
            if self.standardize:
                atom_reps = (atom_reps - self.feat_mean_) / self.feat_std_
            for a in range(n_at):
                idx = self.elem_to_idx_.get(int(q[a]), None)
                if idx is None:
                    continue
                col0 = idx * block
                X[s, col0:col0 + self.n_feat_] += scale * atom_reps[a]
                X[s, col0 + self.n_feat_] += scale

        return X

    def fit(self, reps, charges_list, y):
        y = np.asarray(y, dtype=np.float64)
        self.n_feat_ = reps[0].shape[-1]
        all_q = np.concatenate([np.asarray(q, dtype=np.int64) for q in charges_list])
        self.elems_ = np.unique(all_q)
        self.elem_to_idx_ = {int(z): i for i, z in enumerate(self.elems_)}

        if self.standardize:
            all_atoms = np.vstack([reps[s][:len(charges_list[s])] for s in range(len(charges_list))])
            self.feat_mean_ = all_atoms.mean(axis=0)
            self.feat_std_ = all_atoms.std(axis=0)
            self.feat_std_[self.feat_std_ < 1e-12] = 1.0

        X = self._build_design_matrix(reps, charges_list)
        n_params = X.shape[1]
        A = X.T @ X
        # Regularize feature weights (and very lightly regularize elemental biases)
        block = self.n_feat_ + 1
        reg = np.full(n_params, self.alpha, dtype=np.float64)
        reg[block - 1::block] = min(self.alpha, 1e-6)
        A[np.diag_indices(n_params)] += reg
        self.weights_ = np.linalg.solve(A, X.T @ y)
        return self

    def predict(self, reps, charges_list):
        X = self._build_design_matrix(reps, charges_list)
        return X @ self.weights_


class InducingLocalKRR:
    """
    Scalable inducing-point / Nyström local atomic delta-kernel KRR:

        y_pred(S) = sum_{i in S} w_S * [ b_{Z_i} + sum_{m: Z_m = Z_i} alpha_m k(x_{S,i}, u_m) ]

    where w_S = 1/N_S for intensive targets ('mean') or 1 for extensive targets ('sum'),
    k(x, u) is a local Laplacian or RBF kernel on the 40-D p-cMBDF atomic features,
    and {u_m} is a stratified subset of M inducing atomic environments chosen from the
    training set.

    Complexity: O(N_atoms * M + M^3) — scales linearly with dataset size, supports
    arbitrary unit-cell sizes, is exact-supercell-invariant in 'mean' mode, and
    preserves full local element-matched resolution.
    """

    def __init__(self, n_inducing=1000, gamma=0.05, alpha=1e-4,
                 metric='laplacian', mode='mean', standardize=True,
                 random_state=42):
        self.n_inducing = n_inducing
        self.gamma = gamma
        self.alpha = alpha
        self.metric = metric
        self.mode = mode
        self.standardize = standardize
        self.random_state = random_state

        self.elems_ = None
        self.elem_to_idx_ = None
        self.feat_mean_ = None
        self.feat_std_ = None
        self.inducing_by_elem_ = None
        self.inducing_offsets_ = None
        self.n_inducing_actual_ = 0
        self.coef_ = None

    def _local_kernel(self, A, B):
        if self.metric == 'laplacian':
            D = cdist(A, B, metric='cityblock')
            return np.exp(-self.gamma * D)
        elif self.metric == 'rbf':
            D = cdist(A, B, metric='sqeuclidean')
            return np.exp(-self.gamma * D)
        raise ValueError("metric must be 'laplacian' or 'rbf'")

    def _build_feature_matrix(self, reps, charges_list):
        n_struct = len(charges_list)
        n_elems = len(self.elems_)
        n_cols = self.n_inducing_actual_ + n_elems
        Phi = np.zeros((n_struct, n_cols), dtype=np.float64)

        # Group all atoms by element for vectorized cdist calls
        elem_atoms = {z: [] for z in self.elems_}
        elem_struct_ids = {z: [] for z in self.elems_}
        elem_weights = {z: [] for z in self.elems_}

        for s in range(n_struct):
            q = charges_list[s]
            n_at = len(q)
            if n_at == 0:
                continue
            w = 1.0 / n_at if self.mode == 'mean' else 1.0
            atom_reps = reps[s][:n_at]
            if self.standardize:
                atom_reps = (atom_reps - self.feat_mean_) / self.feat_std_
            for a in range(n_at):
                z = int(q[a])
                if z in elem_atoms:
                    elem_atoms[z].append(atom_reps[a])
                    elem_struct_ids[z].append(s)
                    elem_weights[z].append(w)

        for e_idx, z in enumerate(self.elems_):
            z = int(z)
            if len(elem_atoms[z]) == 0:
                continue
            A = np.asarray(elem_atoms[z], dtype=np.float64)
            s_ids = np.asarray(elem_struct_ids[z], dtype=np.int64)
            ws = np.asarray(elem_weights[z], dtype=np.float64)

            U = self.inducing_by_elem_[z]
            c0, c1 = self.inducing_offsets_[z]
            K_au = self._local_kernel(A, U) * ws[:, None]

            np.add.at(Phi[:, c0:c1], s_ids, K_au)
            np.add.at(Phi[:, self.n_inducing_actual_ + e_idx], s_ids, ws)

        return Phi

    def fit(self, reps, charges_list, y):
        y = np.asarray(y, dtype=np.float64)
        rng = np.random.RandomState(self.random_state)

        # Collect all training atoms grouped by element
        atoms_by_elem = {}
        for s in range(len(charges_list)):
            q = charges_list[s]
            n_at = len(q)
            atom_reps = reps[s][:n_at]
            for a in range(n_at):
                z = int(q[a])
                atoms_by_elem.setdefault(z, []).append(atom_reps[a])

        self.elems_ = np.array(sorted(atoms_by_elem.keys()), dtype=np.int64)
        self.elem_to_idx_ = {int(z): i for i, z in enumerate(self.elems_)}

        all_atoms = np.vstack([np.asarray(atoms_by_elem[int(z)], dtype=np.float64)
                               for z in self.elems_])
        if self.standardize:
            self.feat_mean_ = all_atoms.mean(axis=0)
            self.feat_std_ = all_atoms.std(axis=0)
            self.feat_std_[self.feat_std_ < 1e-12] = 1.0

        # Stratified selection of inducing atomic environments across elements
        total_atoms = len(all_atoms)
        target_m = min(self.n_inducing, total_atoms)
        self.inducing_by_elem_ = {}
        self.inducing_offsets_ = {}
        offset = 0

        for z in self.elems_:
            z = int(z)
            arr = np.asarray(atoms_by_elem[z], dtype=np.float64)
            if self.standardize:
                arr = (arr - self.feat_mean_) / self.feat_std_
            # Allocate at least 1 inducing point per element, rest proportional to frequency
            quota = max(1, int(round(target_m * (len(arr) / total_atoms))))
            quota = min(quota, len(arr))
            chosen = rng.choice(len(arr), size=quota, replace=False)
            self.inducing_by_elem_[z] = arr[chosen]
            self.inducing_offsets_[z] = (offset, offset + quota)
            offset += quota

        self.n_inducing_actual_ = offset

        # Build Nyström block-diagonal K_MM for proper RKHS regularization
        n_elems = len(self.elems_)
        n_cols = self.n_inducing_actual_ + n_elems
        Phi = self._build_feature_matrix(reps, charges_list)

        Reg = np.zeros((n_cols, n_cols), dtype=np.float64)
        for z in self.elems_:
            z = int(z)
            c0, c1 = self.inducing_offsets_[z]
            U = self.inducing_by_elem_[z]
            K_uu = self._local_kernel(U, U)
            K_uu[np.diag_indices_from(K_uu)] += 1e-8
            Reg[c0:c1, c0:c1] = self.alpha * K_uu

        # Light regularization on elemental reference offsets
        for e_idx in range(n_elems):
            Reg[self.n_inducing_actual_ + e_idx, self.n_inducing_actual_ + e_idx] = min(self.alpha, 1e-6)

        A = Phi.T @ Phi + Reg
        self.coef_ = np.linalg.solve(A, Phi.T @ y)
        return self

    def predict(self, reps, charges_list):
        Phi = self._build_feature_matrix(reps, charges_list)
        return Phi @ self.coef_
