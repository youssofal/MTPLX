"""Block drafters: a small model proposes a whole block of tokens per round.

``spec`` reads what a checkpoint declares, ``model`` runs its forward and
builds a proposal, ``chain`` drafts one path and checks it against the target
with exact acceptance, and ``probe`` measures tokens per round on a live
target.
"""

from .chain import ChainOutcome, Sampler, accept_chain, draft_chain, target_rows
from .model import BlockDrafter, BlockProposal, ContextRing, TargetHead, load_block_drafter
from .spec import BlockDrafterSpec, DrafterSpecError, ProposalHead, load_spec, spec_from_config

__all__ = [
    "BlockDrafter",
    "BlockDrafterSpec",
    "BlockProposal",
    "ChainOutcome",
    "ContextRing",
    "DrafterSpecError",
    "ProposalHead",
    "Sampler",
    "TargetHead",
    "accept_chain",
    "draft_chain",
    "load_block_drafter",
    "load_spec",
    "spec_from_config",
    "target_rows",
]
