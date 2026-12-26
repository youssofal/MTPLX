"""Request-local dense and paged cache operands for a compiled MTP cohort."""

from dataclasses import dataclass

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache

from ..graphbank import TensorOffsetKVCache, promote_kv_cache_offsets, verify_paged_bucket
from ..rope_origin import RotaryOrigin


class CohortCacheDeclined(ValueError):
    """The solo cache layout cannot participate in this native cohort."""


@dataclass(frozen=True)
class KVLayout:
    adapter: type
    block_size: int = 0
    quantization: object = None
    source_dtypes: tuple = ()
    head_dims: tuple = ()
    static_max_offset: int | None = None
    step: int | None = None
    capacity_step: int = 0
    draft_extent: int = 0

    @classmethod
    def of(cls, row):
        return cls(
            type(row),
            getattr(row, "block_size", 0),
            getattr(row, "kv_quant_config", None),
            tuple(getattr(row, "source_dtypes", ())),
            tuple(getattr(row, "head_dims", ())),
            getattr(row, "static_max_offset", None),
            getattr(row, "step", None),
            getattr(row, "capacity_step", 0),
        )

    @property
    def leaves(self):
        return 5 if self.quantization is not None else 3

    def shadow(self, values, delta):
        keys, tensors, offset = values[:3]
        if self.block_size == 0:
            options = {} if self.step is None else {"step": self.step}
            row = self.adapter(keys, tensors, offset, rope_delta=delta, **options)
            row.capacity_step = self.capacity_step
            return row
        blocks = keys.shape[2] // self.block_size if self.quantization is not None else keys.shape[0]
        params = dict(
            key_cache=keys,
            value_cache=tensors,
            offset=offset,
            block_size=self.block_size,
            num_blocks=blocks,
            rope_delta=delta,
        )
        if self.quantization is not None:
            params.update(
                key_scale_cache=values[3],
                value_scale_cache=values[4],
                kv_quant_config=self.quantization,
                source_dtypes=self.source_dtypes,
                head_dims=self.head_dims,
            )
        row = self.adapter(**params)
        row.static_max_offset = self.static_max_offset
        return row


class CohortKV:
    """Each member retains its storage layout, capacity, logical length and rotary origin."""

    def __init__(self, entries, geometry, *, activation_dtype=None):
        self.bounds = [int(entry.offset) for entry in entries]
        self.rows = []
        for entry in entries:
            # Asking a paged entry for its dense keys would unpack its entire context.
            keys = entry.key_cache if hasattr(entry, "key_cache") else entry.keys
            if keys is None:
                if hasattr(entry, "key_cache"):
                    raise CohortCacheDeclined("the paged cache has no allocated pages")
                shape = (1, geometry.kv_heads, 0, geometry.head_dim)
                dtype = activation_dtype if activation_dtype is not None else getattr(mx, geometry.float_type)
                bank = TensorOffsetKVCache(mx.zeros(shape, dtype=dtype), mx.zeros(shape, dtype=dtype), 0)
            elif isinstance(entry, RotaryOrigin) and hasattr(entry, "cache") and callable(getattr(entry, "demote", None)):
                # A restored compiled adapter may be shared with a snapshot. Own its leaf list and cursor.
                bank = KVLayout.of(entry).shadow(entry.cache, entry.rope_delta)
            else:
                single = [entry]
                _, refused = promote_kv_cache_offsets(single, reserve_tokens=0, preserve_paged=True)
                if refused or not hasattr(single[0], "rope_delta"):
                    raise CohortCacheDeclined(f"cache promotion declined for {type(entry).__name__}: {refused}")
                bank = single[0]
            if len(bank.cache) != KVLayout.of(bank).leaves:
                raise CohortCacheDeclined(f"cache layout has {len(bank.cache)} storage leaves")
            bank.rope_delta = getattr(entry, "rope_delta", None)
            self.rows.append(bank)

    @classmethod
    def bind(cls, members):
        group = cls.__new__(cls)
        group.rows = [member.rows[0] for member in members]
        group.bounds = [member.bounds[0] for member in members]
        return group

    @property
    def offsets(self):
        return mx.stack([row.offset for row in self.rows])

    @offsets.setter
    def offsets(self, values):
        for i, row in enumerate(self.rows):
            row.offset = values[i]


def reserve_member_cache(cache, count, *, initial_dense_grant=0, dense_capacity_step=0, verify=False):
    from ..a3b_mtp_batch import A3BMTPBatchCapacityError
    from ..cache_state import admit_kv_growth, reserve_paged_window
    dense = []
    paged = []
    verify_pages = []
    grown_bytes = tail_bytes = 0
    for entry in cache:
        if isinstance(entry, CohortKV):
            row = entry.rows[0]
            needed = entry.bounds[0] + count
            if isinstance(row, TensorOffsetKVCache):
                capacity = row.keys.shape[2]
                if dense_capacity_step:  # whole steps from its first round on, as a chat alone has (graphbank.stepped_size)
                    row.capacity_step = dense_capacity_step
                    needed = max(needed, capacity + 1 if capacity % dense_capacity_step else 0)
                else:
                    needed = entry.bounds[0] + max(count, initial_dense_grant)
                if needed > capacity:
                    unit = row.capacity_step or row.step
                    following = ((needed + unit - 1) // unit) * unit
                    per_row = sum(leaf.shape[0] * leaf.shape[1] * leaf.shape[3] * leaf.dtype.size
                                  for leaf in (row.keys, row.values))
                    grown_bytes += following * per_row
                    tail_bytes = max(tail_bytes, (following - capacity) * per_row)
                    dense.append((row, needed))
            else:
                if verify:
                    verify_pages.append((row, needed))
                if needed <= row.capacity:
                    continue
                blocks = row._growth_blocks(needed)
                if blocks is None:
                    raise A3BMTPBatchCapacityError(f"request needs {needed} KV rows but its fixed pages hold {row.capacity}")
                paged.append((row, blocks))
    if dense:
        for row, blocks in paged:
            leaves, tail = row._growth_bytes(blocks)
            grown_bytes += leaves
            tail_bytes = max(tail_bytes, tail)
        layout = "mixed" if paged else "dense"
        admit_kv_growth(grown_bytes + tail_bytes, detail=f"{len(dense) + len(paged)} member layers", layout=layout,
                        error_type=MemoryError)
    if paged:
        reserve_paged_window([row for row, _ in paged], count)
    for row, needed in dense:
        row.ensure_capacity(needed)
        mx.eval(row.keys, row.values)
    if verify_pages:
        ceiling = verify_paged_bucket(max(n for _, n in verify_pages), min(row.capacity for row, _ in verify_pages))
        if ceiling is None:
            raise CohortCacheDeclined("paged attention layers have no common verify ceiling")
        for row, _ in verify_pages:
            row.static_max_offset = ceiling


def merge_caches(caches, geometry, *, activation_dtype=None):
    packed = []
    for entries in zip(*caches, strict=True):
        if not isinstance(entries[0], ArraysCache):
            packed.append(CohortKV(entries, geometry, activation_dtype=activation_dtype))
        else:
            recurrent = ArraysCache(2)
            for slot in (0, 1):
                recurrent[slot] = entries[0][slot] if len(entries) == 1 else mx.concatenate([entry[slot] for entry in entries])
            packed.append(recurrent)
    return packed
