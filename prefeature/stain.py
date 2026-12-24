"""Training-reference Reinhard and Macenko. Optional official StainTools Vahadane backend.

Macenko: OD PCA angular percentiles + nonnegative two-stain concentrations.
Two-component NNLS is solved exactly by enumerating active sets (not unconstrained clipping).
Vahadane is never silently replaced by a different dictionary-learning algorithm.
"""
import importlib.metadata
import numpy as np
from PIL import Image
from .core import require
from .descriptors import lab, from_lab, od, tissue


def concentrations(values, matrix):
    matrix = np.asarray(matrix, float)
    require(matrix.shape == (2, 3) and np.linalg.matrix_rank(matrix) == 2, "Degenerate stain matrix")
    values = np.asarray(values, float)
    both = values @ np.linalg.pinv(matrix)
    one0 = np.maximum(values @ matrix[0]/(matrix[0]@matrix[0]), 0)
    one1 = np.maximum(values @ matrix[1]/(matrix[1]@matrix[1]), 0)
    candidates = np.stack([np.zeros_like(both), np.column_stack([one0, np.zeros_like(one0)]),
                           np.column_stack([np.zeros_like(one1), one1]), both], axis=1)
    errors = ((candidates @ matrix-values[:, None, :])**2).sum(-1)
    errors[(candidates < -1e-10).any(-1)] = np.inf
    return np.maximum(candidates[np.arange(len(values)), np.argmin(errors, axis=1)], 0)


def stain_matrix(rgb, method="macenko", beta=.15, alpha=1.):
    require(method == "macenko", "Unsupported internal stain estimator")
    v = od(rgb).reshape(-1, 3)
    v = v[(v > beta).all(axis=1)]
    require(len(v) >= 32, "Insufficient stained tissue for OD PCA")
    values, vectors = np.linalg.eigh(np.cov(v.T))
    require(values[-2] > 1e-6, "Numerically degenerate stain covariance")
    basis = vectors[:, -2:]
    # Deterministic sign conventions before angular percentiles.
    for i in range(2):
        if basis[:, i].sum() < 0:
            basis[:, i] *= -1
    projection = v @ basis
    angles = np.arctan2(projection[:, 1], projection[:, 0])
    low, high = np.percentile(angles, [alpha, 100-alpha])
    m = np.stack([basis @ [np.cos(low), np.sin(low)], basis @ [np.cos(high), np.sin(high)]])
    for i in range(2):
        if m[i].sum() < 0:
            m[i] *= -1
    require((m >= -.05).all(), "Unstable nonphysical stain vectors")
    m = np.maximum(m, 0)
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    if m[0, 0] < m[1, 0]:
        m = m[::-1]
    require(np.linalg.cond(m @ m.T) < 1e4, "Nearly collinear stain vectors")
    return m


def fit_reference(rgb, row, method):
    require(row.get("split") == "train" and row.get("eligibility_status", "eligible") == "eligible",
            "Stain reference must be eligible TRAINING data")
    require(method in {"none", "reinhard", "macenko", "vahadane"}, "Unknown normalization method")
    mask = tissue(rgb)
    require(mask.sum() >= 32, "Insufficient reference tissue")
    result = {"method": method, "reference_id": row["source_image_id"], "reference_sha256": row["sha256"],
              "reference_split": "train", "tissue_OD_norm_threshold": .15,
              "implementation": "prefeature-1.0.0"}
    if method == "reinhard":
        values = lab(rgb)[mask]
        require((values.std(0) > 1e-6).all(), "Degenerate reference LAB variation")
        result.update(mean=values.mean(0).tolist(), std=values.std(0).tolist())
    elif method == "macenko":
        m = stain_matrix(rgb)
        c = concentrations(od(rgb).reshape(-1, 3), m)[mask.ravel()]
        scale = np.percentile(c, 99, axis=0)
        require((scale > 1e-6).all(), "Degenerate reference concentrations")
        result.update(matrix=m.tolist(), concentration_p99=scale.tolist(), beta=.15, alpha=1.)
    elif method == "vahadane":
        try:
            import staintools
            import spams  # noqa: F401 -- optional explicitly installed backend
        except ImportError:
            raise ValueError("Vahadane unavailable: optional staintools + SPAMS backend not installed; no substitute used") from None
        normalizer = staintools.StainNormalizer(method="vahadane")
        normalizer.fit(np.asarray(rgb))
        result.update(matrix=normalizer.stain_matrix_target.tolist(),
                      concentration_p99=normalizer.maxC_target.reshape(-1).tolist(),
                      backend="staintools", backend_version=importlib.metadata.version("staintools"))
    return result


def transform(rgb, params):
    method = params["method"]
    if method == "none":
        return rgb.copy()
    mask = tissue(rgb)
    require(mask.sum() >= 32, "Insufficient tissue; transformation not applied")
    if method == "reinhard":
        value = lab(rgb)
        source = value[mask]
        sd = source.std(0)
        require((sd > 1e-6).all(), "Degenerate source LAB variation")
        value = (value-source.mean(0))/sd*np.array(params["std"])+np.array(params["mean"])
        out = from_lab(value)
    elif method in {"macenko", "vahadane"}:
        if method == "vahadane":
            try:
                import staintools
                from staintools.stain_extraction.vahadane_stain_extractor import VahadaneStainExtractor
            except ImportError:
                raise ValueError("Vahadane backend unavailable") from None
            matrix = VahadaneStainExtractor.get_stain_matrix(np.asarray(rgb))
            # Use the same SPAMS sparse concentration solver as the backend.
            from staintools.miscellaneous.get_concentrations import get_concentrations
            c = get_concentrations(np.asarray(rgb), matrix)
        else:
            matrix = stain_matrix(rgb)
            c = concentrations(od(rgb).reshape(-1, 3), matrix)
        scale = np.percentile(c[mask.ravel()], 99, axis=0)
        require((scale > 1e-6).all(), "Degenerate source stain concentrations")
        c *= np.array(params["concentration_p99"])/scale
        out = np.round(np.clip(256*np.exp(-(c @ np.array(params["matrix"]))) - 1, 0, 255)).astype(np.uint8).reshape((*mask.shape, 3))
    else:
        raise ValueError("Unknown normalization method")
    # Exact background preservation, record any tissue-mask disagreement separately.
    out[~mask] = np.asarray(rgb)[~mask]
    require(np.isfinite(out).all(), "Nonfinite normalization output")
    return Image.fromarray(out)
