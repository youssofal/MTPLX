"""Offline relative-attention basis for Inkling 2 Mini. No per-token transform."""

import hashlib
import json
import re

PROJECTIONS = ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "wo_ud")
V2_LAYOUTS = {"bare-speed-v2": (4, 64), "speed-v2": (8, 128)}
CALIBRATED_RECIPES = {"bare-speed": "bare-speed-v2", "speed": "speed-v2"}
ORDER = 16
SEED = 20261212
KEY = "mtplx_inkling_rotation"
CALIBRATION_KEY = "mtplx_inkling_calibration"
_SHA256 = re.compile(r"[0-9a-f]{64}")

# Pinned source screen. Keep a fold only if it cut the norm-gain-weighted
# relative score RMS by >1% against the same unrotated fitted grid. Grouping
# coordinates by the energy in the relative table helps on some layers.
ORDERS = {
    "bare-speed-v2": {0: 2, 1: 2, 3: 4, 4: 8, 6: 16, 7: 4, 9: 2, 12: 8, 14: 8, 15: 4,
                      16: 4, 18: 4, 19: 2, 20: 8, 21: 2, 22: 8},
    "speed-v2": {0: 8, 6: 16, 14: 8, 16: 4, 18: 4, 19: 4, 20: 8, 21: 2},
}
BY_ENERGY = {"bare-speed-v2": (14, 15, 18, 19, 22), "speed-v2": (14, 18)}


def _sign_bytes():
    # A single shared basis per layer, since all heads read the same relative table.
    bits = hashlib.shake_256(str(SEED).encode()).digest(24 * ORDER // 8)
    return bytes(1 if byte & (1 << bit) else 255 for byte in bits for bit in range(7, -1, -1))


def signs():
    import numpy as np

    return np.frombuffer(_sign_bytes(), dtype=np.int8).reshape(24, ORDER)


def descriptor(recipe):
    bits, group = V2_LAYOUTS[recipe]
    return {
        "version": 1, "type": "signed-sylvester", "seed": SEED,
        "orders": {str(i): n for i, n in ORDERS[recipe].items()},
        "sort_by_basis_energy": list(BY_ENERGY[recipe]),
        "axis": "relative-head", "layout": "folded-wr-gain-and-relative-basis",
        "signs_sha256": hashlib.sha256(_sign_bytes()).hexdigest(),
        "bits": bits, "group_size": group,
    }


def fold(recipe, layer, weight, gain, basis):
    """R = normalized block Hadamard times signed permutation. For each head, clip(R diag(g) W x)ᵀ R B = clip(diag(g) W x)ᵀ B.

    The clip is scalar per head, after the learned gain. Absorb that gain first
    and replace it with ones. Never rotate through the K/V convolutions or gate.
    """
    import numpy as np

    order = ORDERS[recipe][layer]
    h = np.ones((1, 1), dtype=weight.dtype)
    for _ in range(order.bit_length() - 1):
        h = np.block([[h, h], [h, -h]])
    h = np.kron(np.eye(ORDER // order, dtype=weight.dtype), h) / weight.dtype.type(np.sqrt(order))
    if layer in BY_ENERGY[recipe]:
        idx = np.argsort(np.square(basis).sum(axis=1))
        h = h[:, np.argsort(idx)]
    r = h * signs()[layer]
    w = weight.reshape(*gain.shape, -1) * gain[..., None]
    return (r @ w).reshape(weight.shape), np.ones_like(gain), r @ basis


def _matches_spec(rot, spec):
    return isinstance(rot, dict) and type(rot.get("version")) is int and rot == spec


def _valid_calibration(fit, *, spec=None):
    if not isinstance(fit, dict):
        return False
    keys = {"version", "moments_sha256"} if spec is None else {"version", "moments_sha256", "rotation"}
    if set(fit) != keys:
        return False
    if type(fit["version"]) is not int or fit["version"] != 1:
        return False
    moments = fit["moments_sha256"]
    if not isinstance(moments, str) or not _SHA256.fullmatch(moments):
        return False
    return True if spec is None else _matches_spec(fit["rotation"], spec)


def _resolve_recipe(manifest, config):
    """Return ``(v2_recipe, spec, calibrated)`` for a folded pack, or ``None`` for legacy packs."""
    if not isinstance(manifest, dict) or not isinstance(config, dict):
        raise ValueError("Inkling pack metadata must be JSON objects")
    recipe = manifest.get("recipe")
    has_rot = KEY in config or KEY in manifest
    has_cal = CALIBRATION_KEY in config or CALIBRATION_KEY in manifest
    if recipe in V2_LAYOUTS:
        spec = descriptor(recipe)
        if not (_matches_spec(manifest.get(KEY), spec) and _matches_spec(config.get(KEY), spec)):
            raise ValueError("Inkling V2 rotation metadata differs from the folded pack recipe")
        if has_cal:
            if (
                CALIBRATION_KEY not in manifest
                or CALIBRATION_KEY not in config
                or manifest[CALIBRATION_KEY] != config[CALIBRATION_KEY]
            ):
                raise ValueError("Inkling V2 calibration metadata differs from the pack manifest")
            if not (
                _valid_calibration(manifest[CALIBRATION_KEY])
                and _valid_calibration(config[CALIBRATION_KEY])
            ):
                raise ValueError("Inkling V2 calibration metadata is invalid or mixes rotation fields")
        return recipe, spec, has_cal
    if has_rot:
        raise ValueError("Inkling rotation has no matching V2 pack manifest")
    if not has_cal:
        return None
    if recipe not in CALIBRATED_RECIPES:
        raise ValueError("Inkling calibration metadata has no matching pack recipe")
    if (
        CALIBRATION_KEY not in manifest
        or CALIBRATION_KEY not in config
        or manifest[CALIBRATION_KEY] != config[CALIBRATION_KEY]
    ):
        raise ValueError("Inkling calibration metadata differs from the pack manifest")
    v2_recipe = CALIBRATED_RECIPES[recipe]
    spec = descriptor(v2_recipe)
    cal = config[CALIBRATION_KEY]
    if not isinstance(cal, dict):
        raise ValueError("Inkling calibration metadata is invalid")
    if not _matches_spec(cal.get("rotation"), spec):
        raise ValueError("Inkling calibration rotation metadata differs from the folded pack recipe")
    if not (
        _valid_calibration(manifest[CALIBRATION_KEY], spec=spec)
        and _valid_calibration(cal, spec=spec)
    ):
        raise ValueError("Inkling calibration metadata is invalid")
    return v2_recipe, spec, True


def calibrated_layout(manifest, config):
    """Return ``(bits, group_size)`` for a calibrated folded pack, or ``None``."""
    try:
        resolved = _resolve_recipe(manifest, config)
    except ValueError:
        return None
    if resolved is None or not resolved[2]:
        return None
    return V2_LAYOUTS[resolved[0]]


def validate(path, config, modes=None):
    """Reject mismatched folded or calibrated Inkling packs before allocating any model buffers."""
    stamp = path / "mtplx-pack.json"
    manifest = json.loads(stamp.read_text()) if stamp.exists() else {}
    resolved = _resolve_recipe(manifest, config)
    if resolved is None:
        return
    v2_recipe, spec, _ = resolved
    if modes is None:
        from .layout import source_modes

        modes = source_modes(path, config["text_config"]["num_hidden_layers"])
    expected = {"bits": spec["bits"], "group_size": spec["group_size"]}
    precision = config.get("mtplx_inkling_precision", {})
    names = {f"model.llm.layers.{i}.attn.{name}.weight" for i in range(24) for name in PROJECTIONS}
    names.update(("model.llm.embed.weight", "model.llm.unembed.weight"))
    if precision != dict.fromkeys(names, expected):
        raise ValueError("Inkling affine layout differs from the pack recipe")
    native = 20 if v2_recipe == "speed-v2" else None
    expected_modes = ["mxfp8" if i == native else "nvfp4" for i in range(24)]
    if modes != expected_modes or config.get("mtplx_inkling_expert_storage"):
        raise ValueError("Inkling expert modes disagree with the pack recipe")
