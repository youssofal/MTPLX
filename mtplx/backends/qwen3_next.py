"""Qwen3-Next native MTP backend.

v0.1 ships only this backend.  The heavy runtime imports remain lazy so the
registry and CLI inspection path stay usable without MLX installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import DraftTokens, ModelState, MTPBackend, VerifyOutput
from mtplx.profiles import DEFAULT_PROFILE_NAME, get_profile


class Qwen3NextMTPBackend(MTPBackend):
    arch_id = "qwen3-next-mtp"

    def load(self, model_path: Path) -> ModelState:
        from mtplx.mtp_patch import MTPContract
        from mtplx.runtime import load

        runtime = load(model_path, mtp=True, contract=MTPContract())
        return ModelState(
            model_path=Path(model_path),
            runtime=runtime,
            metadata={"arch_id": self.arch_id},
        )

    def verify(self, state: ModelState, draft_tokens: DraftTokens, hidden: Any) -> VerifyOutput:
        raise NotImplementedError("Qwen3NextMTPBackend.verify is wired through generation.py in v0.1")

    def propose(self, state: ModelState, hidden: Any) -> DraftTokens:
        raise NotImplementedError("Qwen3NextMTPBackend.propose is wired through generation.py in v0.1")

    def recommended_profile(self) -> str:
        return DEFAULT_PROFILE_NAME

    def recommended_draft_env(self) -> dict[str, str]:
        """Native replay env enabling ``qwen35.draft`` on Qwen 3.5 / 3.6 MoE trunks."""
        return {
            "MTPLX_DRAFT_PROGRAM": "1",
            "MTPLX_DRAFT_PROGRAM_NATIVE": "1",
        }

    def health(self, runtime: Any | None = None) -> dict[str, Any]:
        from mtplx.engine import sites_qwen35

        profile = get_profile("performance-cold")
        draft_env = self.recommended_draft_env()
        draft_eligible = sites_qwen35.serves_draft(runtime) if runtime is not None else None
        return {
            "arch_id": self.arch_id,
            "runtime_path": "mtplx.runtime + mtplx.generation",
            "native_sites": {
                "verify": sites_qwen35.VERIFY,
                "draft": sites_qwen35.DRAFT,
                "dense_verify": sites_qwen35.DENSE_VERIFY,
                "dense_shapes": [list(shape) for shape in sites_qwen35.dense_verify_shapes()],
                "draft_eligible": draft_eligible,
                "draft_recommended_env": draft_env,
            },
            "performance_cold_requirements": {
                "env": profile.env_dict(),
                "draft_lm_head": (
                    None
                    if profile.draft_lm_head is None
                    else {
                        "bits": profile.draft_lm_head.bits,
                        "group_size": profile.draft_lm_head.group_size,
                        "mode": profile.draft_lm_head.mode,
                    }
                ),
            },
        }
