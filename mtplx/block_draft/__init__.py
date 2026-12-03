"""Clean-room MTPLX block drafters: a small model proposes a whole block or tree per round.

``spec`` reads what a checkpoint declares, ``model`` runs its forward and
builds a proposal (plus MTPLX-native save/load and tree-path ring commits),
``chain`` drafts chains or trees and verifies them via C2/C4 contracts, and
``probe`` measures tokens per round on a live target.
"""

from .chain import (
    ChainOutcome,
    Sampler,
    accept_chain,
    build_block_draft_tree,
    draft_chain,
    target_rows,
    verify_block_proposal,
)
from .model import (
    BlockDrafter,
    BlockProposal,
    ContextRing,
    TargetHead,
    load_block_drafter,
    save_block_drafter,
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
    "BlockDrafter",
    "BlockDrafterSpec",
    "BlockProposal",
    "ChainOutcome",
    "ContextRing",
    "DrafterSpecError",
    "ProposalHead",
    "SUPPORTED_BACKBONES",
    "Sampler",
    "TargetHead",
    "accept_chain",
    "build_block_draft_tree",
    "draft_chain",
    "load_block_drafter",
    "load_spec",
    "save_block_drafter",
    "spec_from_config",
    "target_rows",
    "verify_block_proposal",
]
