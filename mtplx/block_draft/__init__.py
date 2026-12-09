"""Clean-room MTPLX block drafters: a small model proposes a whole block or tree per round.

``spec`` reads what a checkpoint declares, ``model`` runs its forward and
builds a proposal (plus MTPLX-native save/load and tree-path ring commits),
``quantize`` provides fast 4-bit/8-bit backbone quantization, ``runtime`` runs
fixed-capacity circular rings with compiled and native ``ReplaySite`` proposals,
``chain`` drafts chains or trees and verifies them via C2/C4 contracts,
``serve_loop`` drives production multi-width target verify and generation, and
``probe`` measures tokens per round on a live target.
"""

from .chain import (
    ChainOutcome,
    Sampler,
    accept_chain,
    batched_stochastic_accept,
    batched_stochastic_accept_from_step_read,
    batched_target_distributions,
    build_block_draft_tree,
    draft_chain,
    target_rows,
    verify_block_proposal,
)
from .depth import (
    CausalDepthController,
    ConditionedAcceptanceRates,
    ContextCostTable,
    SharedDepthStats,
    causal_depth_controller_enabled,
    context_bucket,
    default_depth_candidates,
    extra_probe_row_enabled,
    get_shared_depth_stats,
)
from .model import (
    BlockDrafter,
    BlockProposal,
    ContextRing,
    TargetHead,
    load_block_drafter,
    save_block_drafter,
)
from .probe import reduce_widened_tap
from .quantize import (
    QUANT_BITS_ENV,
    drafter_parameter_bytes,
    drafter_quantization_info,
    quantize_block_drafter,
    resolve_quant_bits,
)
from .runtime import (
    PROPOSE_SITE,
    FastBlockDrafterRuntime,
    StaticContextRing,
)
from .serve_loop import (
    BLOCK_DRAFTER_ENV,
    DEFAULT_BLOCK_DRAFTER_SUBDIR,
    VERIFY_SITE,
    BlockDraftGenerationResult,
    BlockDraftTargetAdapter,
    VerifyStepResult,
    block_drafter_dir_has_weights,
    generate_block_draft,
    load_or_cached_block_drafter,
    resolve_block_drafter_path,
    resolve_hf_cache_block_drafter_snapshot,
)
from .spec import (
    SUPPORTED_BACKBONES,
    BlockDrafterSpec,
    DrafterSpecError,
    ProposalHead,
    load_spec,
    spec_from_config,
)

__all__ = [
    "BLOCK_DRAFTER_ENV",
    "BlockDraftGenerationResult",
    "BlockDraftTargetAdapter",
    "BlockDrafter",
    "BlockDrafterSpec",
    "BlockProposal",
    "CausalDepthController",
    "ChainOutcome",
    "ConditionedAcceptanceRates",
    "ContextCostTable",
    "ContextRing",
    "DEFAULT_BLOCK_DRAFTER_SUBDIR",
    "DrafterSpecError",
    "FastBlockDrafterRuntime",
    "PROPOSE_SITE",
    "ProposalHead",
    "QUANT_BITS_ENV",
    "SUPPORTED_BACKBONES",
    "Sampler",
    "SharedDepthStats",
    "StaticContextRing",
    "TargetHead",
    "VERIFY_SITE",
    "VerifyStepResult",
    "accept_chain",
    "batched_stochastic_accept",
    "batched_stochastic_accept_from_step_read",
    "batched_target_distributions",
    "build_block_draft_tree",
    "causal_depth_controller_enabled",
    "context_bucket",
    "default_depth_candidates",
    "draft_chain",
    "drafter_parameter_bytes",
    "drafter_quantization_info",
    "extra_probe_row_enabled",
    "generate_block_draft",
    "get_shared_depth_stats",
    "load_block_drafter",
    "load_or_cached_block_drafter",
    "load_spec",
    "quantize_block_drafter",
    "reduce_widened_tap",
    "resolve_block_drafter_path",
    "resolve_hf_cache_block_drafter_snapshot",
    "block_drafter_dir_has_weights",
    "resolve_quant_bits",
    "save_block_drafter",
    "spec_from_config",
    "target_rows",
    "verify_block_proposal",
]
