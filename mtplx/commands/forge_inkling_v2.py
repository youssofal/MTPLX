"""CPU-only Inkling V2 conversion, bounded by one packed matrix and one working tile."""

import numpy as np

from mtplx.models.inkling.hadamard import ORDERS, fold
from .forge_inkling_quant import (
    EMBED, HEAD, NVFP4_DENOMINATOR, _E2M1, _E2M1_MID, _E4M3, _PROJECTION,
    _round_bf16, bf16_to_f32, f32_to_bf16, pack_codes,
)


def fit_groups(x, bits, importance):
    """Fit positive and negative codebooks, comparing error *after* BF16 storage.

    Squared norm gains approximate the diagonal of the input second moment.
    This is a weight-only proxy, not an activation calibration dataset.
    """
    levels = (1 << bits) - 1
    lo = x.min(axis=1, keepdims=True)
    hi = x.max(axis=1, keepdims=True)
    centre = (lo + hi) * 0.5
    half = (hi - lo) * 0.5
    best = np.full_like(lo, np.inf)
    scales, biases = np.empty_like(lo), np.empty_like(lo)
    codes = np.empty(x.shape, np.uint8)
    weights = importance / importance.sum(axis=1, keepdims=True)
    mean = (x * weights).sum(axis=1, keepdims=True)
    weighted = (x - mean) * weights
    for factor in ((1., .95, .9, .85, .8) if bits == 4 else (1., .992)):
        scale = np.maximum(half * (2 * factor / levels), 1e-12)
        bias = centre - half * factor
        for _ in range(3 if bits == 4 else 1):
            q = np.clip(np.rint((x - bias) / scale), 0, levels)
            qmean = (q * weights).sum(axis=1, keepdims=True)
            var = (np.square(q - qmean) * weights).sum(axis=1, keepdims=True)
            cov = (q * weighted).sum(axis=1, keepdims=True)
            fit = cov / np.maximum(var, 1e-12)
            scale = np.where(fit > 1e-12, fit, scale)
            bias = mean - qmean * scale
        stored = _round_bf16(scale)
        # Recenter using the actual stored slope. Either endpoint can be more
        # accurately represented in BF16, particularly on the 8-bit grid.
        low = mean - stored * qmean
        for slope, edge in ((stored, low), (-stored, low + levels * stored)):
            edge = _round_bf16(edge)
            q = np.clip(np.rint((x - edge) / slope), 0, levels)
            err = (np.square(q * slope + edge - x) * weights).sum(axis=1, keepdims=True)
            take = err < best
            np.copyto(codes, q, where=take, casting="unsafe")
            np.copyto(scales, slope, where=take)
            np.copyto(biases, edge, where=take)
            np.minimum(best, err, out=best)
    return codes, scales, biases


def recode_expert(raw, exponents):
    """MXFP8 to NVFP4. Search E4M3 scales near max/6, max/4 and max/3.

    Each 32-value input group has one power-of-two scale. Tabulate exact
    squared errors per (exponent, scale, magnitude) once per expert instead
    of repeatedly expanding or rounding the whole tensor for every trial.
    """
    mag = (raw & 127).reshape(-1, 16)
    first, last = int(exponents.min()), int(exponents.max())
    if mag.max() == 127 or last == 255:
        raise ValueError("Non-finite MXFP8 expert")
    exp = np.repeat(exponents.reshape(-1).astype(np.int32) - first, 2)
    values = np.ldexp(_E4M3[None, :], np.arange(first - 127, last - 126, dtype=np.int32)[:, None])
    top = values[exp, mag.max(axis=1)]
    amax = top.max()
    outer = amax / np.float32(NVFP4_DENOMINATOR)
    steps = _E4M3 * outer
    centre = np.searchsorted(steps * 6, top).astype(np.int32)
    scaled = values[:, None, :] / np.where(steps > 0, steps, 1)[None, :, None]
    table = np.searchsorted(_E2M1_MID, scaled).astype(np.uint8)
    error = np.square(values[:, None, :] - _E2M1[table] * steps[None, :, None])
    best = np.full_like(top, np.inf)
    winner = np.zeros_like(centre)
    for shift in (-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8):
        candidate = np.clip(centre + shift, 0, 126)
        err = error[exp[:, None], candidate[:, None], mag].sum(axis=1)
        np.copyto(winner, candidate, where=err < best)
        np.minimum(best, err, out=best)
    q = table[exp[:, None], winner[:, None], mag].reshape(raw.shape)
    q |= ((raw >> 4) & 8) * (q != 0)
    codes = q[:, ::2] | (q[:, 1::2] << 4)
    scales = winner.astype(np.uint8).reshape(raw.shape[0], -1)
    norm = np.square(values[exp[:, None], mag]).sum(dtype=np.float64)
    return codes, scales, amax, best.sum(dtype=np.float64), norm


class Conversion:
    def __init__(self, path, start, header, checkpoint, recipe):
        self.path, self.start, self.header = path, start, header
        self.checkpoint = checkpoint or (lambda: None)
        self.folded = {}
        for layer in ORDERS[recipe]:
            self.checkpoint()
            prefix = f"model.llm.layers.{layer}.attn."
            keys = [prefix + name for name in ("wr_du.weight", "rel_l2_clip.scale", "rel_logits_proj.proj")]
            self.folded.update(zip(keys, fold(recipe, layer, *(self.dense(k) for k in keys))))

    def source(self, key):
        entry = self.header[key]
        dtype = {"BF16": "<u2", "F8_E4M3": "u1", "U8": "u1"}[entry["dtype"]]
        return np.memmap(self.path, mode="r", dtype=dtype, shape=tuple(entry["shape"]),
                         offset=self.start + entry["data_offsets"][0])

    def dense(self, key):
        return bf16_to_f32(self.source(key))

    def importance(self, key):
        if key == EMBED:
            gain = self.dense("model.llm.embed_norm.weight")
        elif key == HEAD:
            gain = self.dense("model.llm.norm.weight")
        else:
            layer, proj = _PROJECTION.fullmatch(key).groups()
            if proj == "wo_ud":
                return np.ones(self.header[key]["shape"][1], np.float32)
            prefix = f"model.llm.layers.{layer}."
            branch = {"wk_dv": "k", "wv_dv": "v"}.get(proj, "q")
            name = prefix + "attn_norm.weight"
            gain = self.dense(name if name in self.header else prefix + branch + "_input_norm.weight")
        # Damp the proxy: retain a uniform contribution for poorly predicted channels.
        power = np.square(gain)
        return power + 0.25 * power.mean()

    def affine(self, key, bits, group):
        src = self.folded[key] if key in self.folded else self.source(key)
        rows, width = src.shape
        codes = np.empty((rows, width * bits // 32), np.uint32)
        scales = np.empty((rows, width // group), np.uint16)
        biases = np.empty_like(scales)
        imp = self.importance(key).reshape(-1, group)
        err = norm = werr = wnorm = 0.
        for i in range(0, rows, 512):
            self.checkpoint()
            tile = src[i:i + 512]
            x = (tile if tile.dtype == np.float32 else bf16_to_f32(tile)).reshape(-1, group)
            weight = np.tile(imp, (len(tile), 1))
            q, s, b = fit_groups(x, bits, weight)
            codes[i:i + 512] = pack_codes(q.reshape(-1, width), bits)
            scales[i:i + 512] = f32_to_bf16(s).reshape(len(tile), -1)
            biases[i:i + 512] = f32_to_bf16(b).reshape(len(tile), -1)
            residual, power = np.square(q * s + b - x), np.square(x)
            err += residual.sum(dtype=np.float64)
            norm += power.sum(dtype=np.float64)
            werr += (weight * residual).sum(dtype=np.float64)
            wnorm += (weight * power).sum(dtype=np.float64)
        return codes, scales, biases, {"relative_rms_error": float(np.sqrt(err / norm)),
                                       "gain_weighted_relative_rms_error": float(np.sqrt(werr / wnorm))}

    def experts(self, key):
        src, exp = self.source(key), self.source(key + "_scale")
        count, rows, cols = src.shape
        codes = np.empty((count, rows, cols // 2), np.uint8)
        scales = np.empty((count, rows, cols // 16), np.uint8)
        amax = np.empty(count, np.float32)
        err = norm = 0.
        for i in range(count):
            self.checkpoint()
            codes[i], scales[i], amax[i], e, n = recode_expert(src[i], exp[i])
            err += e
            norm += n
        return codes, scales, amax, {"relative_rms_error": float(np.sqrt(err / norm))}
