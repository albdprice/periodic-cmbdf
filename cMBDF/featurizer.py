"""
Scikit-learn compatible featurizer for p-cMBDF.

Accepts ASE Atoms objects, pymatgen Structure/Molecule objects, or raw
(charges, coords, cell) tuples and works directly inside sklearn Pipelines.

Example:
    from ase.build import bulk
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import Ridge
    from cMBDF import PCMBDFFeaturizer

    structures = [bulk("Si", "diamond", a=5.43), bulk("Cu", "fcc", a=3.615)]
    featurizer = PCMBDFFeaturizer(preset="solid_full", pooling="mean")
    X = featurizer.fit_transform(structures)
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from cMBDF.pcmbdf import generate_pcmbdf
from cMBDF.pcmbdf_models import ElementNormalizer, pool_representations


def _unpack_structure(obj):
    """Convert an ASE Atoms, pymatgen Structure/Molecule, or (Z, R, cell) tuple."""
    if isinstance(obj, (tuple, list)) and len(obj) in (2, 3):
        charges = np.asarray(obj[0], dtype=np.float64)
        coords = np.asarray(obj[1], dtype=np.float64)
        if len(obj) == 3 and obj[2] is not None:
            cell = np.asarray(obj[2], dtype=np.float64)
            pbc = (True, True, True)
        else:
            cell = np.eye(3, dtype=np.float64) * 50.0
            pbc = (False, False, False)
        return charges, coords, cell, pbc

    # ASE Atoms
    if hasattr(obj, "get_atomic_numbers") and hasattr(obj, "get_positions"):
        charges = np.asarray(obj.get_atomic_numbers(), dtype=np.float64)
        coords = np.asarray(obj.get_positions(), dtype=np.float64)
        pbc_raw = obj.get_pbc()
        pbc = tuple(bool(x) for x in pbc_raw)
        cell = np.asarray(obj.get_cell().array, dtype=np.float64) if any(pbc) else np.eye(3, dtype=np.float64) * 50.0
        return charges, coords, cell, pbc

    # pymatgen Structure or Molecule
    if hasattr(obj, "atomic_numbers") and hasattr(obj, "cart_coords"):
        charges = np.asarray(obj.atomic_numbers, dtype=np.float64)
        coords = np.asarray(obj.cart_coords, dtype=np.float64)
        if hasattr(obj, "lattice") and obj.lattice is not None:
            cell = np.asarray(obj.lattice.matrix, dtype=np.float64)
            pbc = tuple(bool(x) for x in getattr(obj.lattice, "pbc", (True, True, True)))
        else:
            cell = np.eye(3, dtype=np.float64) * 50.0
            pbc = (False, False, False)
        return charges, coords, cell, pbc

    raise TypeError(
        "Each structure must be an ASE Atoms object, a pymatgen Structure/Molecule, "
        "or a (charges, coords, cell) tuple."
    )


class PCMBDFFeaturizer(BaseEstimator, TransformerMixin):
    """
    Scikit-learn compatible transformer computing p-cMBDF descriptors.

    Parameters
    ----------
    preset : str or None, default='auto'
        Feature configuration:
        - 'core': 40-D core p-cMBDF
        - 'solid_compact': 78-D (multi-scale 3-body + reciprocal Ewald)
        - 'solid_full': 388-D (78-D + multi-chem + Steinhardt + fixed 2-hop)
        - 'molecule_extended': 156-D (40-D + multi-chem + Steinhardt)
        - 'auto': 'solid_full' if periodic else 'molecule_extended'
    pooling : {'mean', 'sum', 'none'}, default='mean'
        Structure-level aggregation. 'mean' is supercell-invariant for intensive
        properties; 'none' returns per-atom padded arrays (n_structs, max_atoms, D).
    rcut : float or None, default=None
        Radial cutoff in Angstrom (defaults to 6.0 for periodic, 10.0 for molecules).
    elem_specific : bool, default=True
        Use Alvarez/Bondi element-specific van der Waals radial widths.
    normalize : bool, default=True
        Fit per-element normalization strictly on fit() data and apply in transform().
    norm_mode : {'mean', 'max'}, default='mean'
        Normalization statistic when normalize=True.
    backend : {'numba', 'torch'}, default='numba'
        Computation backend.
    n_jobs : int, default=-1
        Number of CPU workers for the Numba backend.
    device : str, default='cpu'
        Device for the PyTorch backend.
    """

    def __init__(
        self,
        preset="auto",
        pooling="mean",
        rcut=None,
        elem_specific=True,
        normalize=True,
        norm_mode="mean",
        backend="numba",
        n_jobs=-1,
        device="cpu",
    ):
        self.preset = preset
        self.pooling = pooling
        self.rcut = rcut
        self.elem_specific = elem_specific
        self.normalize = normalize
        self.norm_mode = norm_mode
        self.backend = backend
        self.n_jobs = n_jobs
        self.device = device

    def _compute_raw(self, X):
        unpacked = [_unpack_structure(s) for s in X]
        charges = [u[0] for u in unpacked]
        coords = [u[1] for u in unpacked]
        cells = [u[2] for u in unpacked]
        pbcs = [u[3] for u in unpacked]
        pbc_any = any(any(p) for p in pbcs)

        rcut_eff = (6.0 if pbc_any else 10.0) if self.rcut is None else float(self.rcut)
        pbc_arg = pbcs[0] if len(set(pbcs)) == 1 else pbcs

        reps, _ = generate_pcmbdf(
            charges,
            coords,
            cells,
            pbc=pbc_arg,
            preset=self.preset,
            rcut=rcut_eff,
            elem_specific=self.elem_specific,
            normalize=False,
            backend=self.backend,
            n_jobs=self.n_jobs,
            device=self.device,
        )
        return np.asarray(reps, dtype=np.float64), charges

    def fit(self, X, y=None):
        reps, charges = self._compute_raw(X)
        self.n_features_out_ = reps.shape[-1]
        if self.normalize:
            self.normalizer_ = ElementNormalizer(mode=self.norm_mode)
            self.normalizer_.fit(reps, charges)
        else:
            self.normalizer_ = None
        return self

    def transform(self, X):
        reps, charges = self._compute_raw(X)
        if getattr(self, "normalizer_", None) is not None:
            reps = self.normalizer_.transform(reps, charges)
        if self.pooling == "none":
            return reps
        if self.pooling in ("mean", "sum"):
            return pool_representations(reps, charges, mode=self.pooling)
        raise ValueError("pooling must be 'mean', 'sum', or 'none'")

    def fit_transform(self, X, y=None):
        reps, charges = self._compute_raw(X)
        self.n_features_out_ = reps.shape[-1]
        if self.normalize:
            self.normalizer_ = ElementNormalizer(mode=self.norm_mode)
            reps = self.normalizer_.fit_transform(reps, charges)
        else:
            self.normalizer_ = None
        if self.pooling == "none":
            return reps
        if self.pooling in ("mean", "sum"):
            return pool_representations(reps, charges, mode=self.pooling)
        raise ValueError("pooling must be 'mean', 'sum', or 'none'")
