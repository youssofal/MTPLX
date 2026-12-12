"""Request-local control for the checked, sampled Qwen3.5 4B Metal graph."""

from __future__ import annotations

import logging
from collections import Counter

from . import runtime, sites_qwen35

SAMPLER = (0.6, 0.95, 20)


def qualified_default(config, proofs):
    """The measured 4B packing on M5 Max. All live first-use checks still apply."""
    from ..backends.candidate_shapes import DENSE_4B_SHAPE

    text = config.get("text_config") or {}
    if (config.get("model_type") != "qwen3_5" or text.get("dtype") != "bfloat16"
            or (text.get("hidden_size"), text.get("intermediate_size")) != DENSE_4B_SHAPE
            or not config.get("tie_word_embeddings")):
        return False
    quant = config.get("quantization") or {}

    def affine(spec, bits):
        return (isinstance(spec, dict) and spec.get("bits") in bits
                and spec.get("group_size") == 64 and spec.get("mode") == "affine")

    if (not affine(quant, (5, 6)) or not affine(config.get("mtplx_mtp_quantization"), (4,))
            or not affine(quant.get("language_model.model.embed_tokens"), (6,))):
        return False
    # 24 recurrent layers with five projections and eight attention layers
    # with four. Mixed-width attention needs separate qualification.
    prefix = "language_model.model.layers."
    if sum(name.startswith(prefix) for name in quant) != 24 * 5 + 8 * 4:
        return False
    for layer in range(32):
        if layer % 4 == 3:
            kind, names = "self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")
        else:
            kind, names = "linear_attn", ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
        if not all(affine(quant.get(f"{prefix}{layer}.{kind}.{name}"), (8,)) for name in names):
            return False
    device = getattr(proofs, "identity", None) or {}
    if (device.get("device") != "Apple M5 Max" or device.get("rehearsal")
            or device.get("architecture_override") or device.get("mlx") != "0.32.2"):
        logging.getLogger(__name__).warning(
            "Dense 4B round replay not qualified for device=%s mlx=%s rehearsal=%s architecture_override=%s",
            device.get("device"), device.get("mlx"), device.get("rehearsal"), device.get("architecture_override"),
        )
        return False
    return True


def default_decline(sampler, plan, chain_status, backend, bank):
    """Explain an unavailable checked round before constructing its draft or verify program."""
    if (sampler.temperature, sampler.top_p, sampler.top_k) != SAMPLER:
        return "target_sampler"
    if plan is None:
        return f"sampled_chain:{chain_status}"
    if plan.rows != 65536:
        return "compact_vocabulary"
    if backend != "linear_gdn_from_conv_tape":
        return "capture_backend"
    if bank is None:
        return "bank"
    if getattr(bank, "_generic_read_plan", None) != (sampler.top_k, sampler.temperature, True):
        return "verify_step_read"
    return None


def _policy_state(policy):
    if policy is None:
        return []
    cost = (policy.draft_cost_s + policy.extra_verify_cost_s) * policy.baseline_tok_s
    return [
        policy._cycles_observed, policy.warmup_full_depth_cycles, policy.exploration_interval,
        int(policy._attempt_counts[2] > 0), policy.ewma_alpha,
        max(policy.min_extra_accept_probability, cost * (1.0 + policy.safety_margin)),
        policy.margin_center, policy.margin_scale, policy.confidence_weight, *policy._accept_ewma,
    ]


class DenseDecode:
    """Own the C++ burst between observable stream and routing boundaries."""

    @classmethod
    def open(cls, rt, text, plan, sampler, geometry, *, policy, prompt, stops, tokens, single, streaming):
        if not runtime.enabled() or not hasattr(runtime.native_module(), "DenseMTP"):
            return None, "dense executor unavailable"

        import mlx.core as mx

        from ..adaptive import ExpectedValueDepthPolicy
        from ..backends.candidate_shapes import DENSE_4B_SHAPE
        from ..kernels import draft_step
        from ..kernels.first_use import ProofCache
        from ..sampling import client_controls

        args = text.args
        if (not getattr(rt, "dense_verify_default", False) or not sites_qwen35.serves_dense_shape(rt.model)
                or (args.hidden_size, args.intermediate_size) != DENSE_4B_SHAPE or geometry[0] != mx.bfloat16):
            return None, "unqualified dense geometry or dtype"
        if plan is None or plan.head is not getattr(text, "_mtplx_draft_lm_head", None) or plan.head is None:
            return None, "compact draft head not active"
        desc = draft_step._project_descriptor(plan.head.head)
        if desc is None or desc[1] != plan.rows or not plan.ascending:
            return None, "unqualified compact projection"
        if (client_controls(sampler) or any((s.temperature, s.top_p, s.top_k) != SAMPLER
                                            for s in (sampler, plan))):
            return None, "unqualified dense sampler"
        if policy is not None and not (
            type(policy) is ExpectedValueDepthPolicy and policy.max_depth == 3
            and policy.base_depth == 2 and not policy.accepts_verify_cost
        ):
            return None, "separate adaptive planner"
        step = getattr(rt, "_mtplx_exact_draft", None)
        if step is None:
            step = getattr(rt, "_mtplx_dense_round_step", None)
        if step is None:
            proofs = getattr(rt, "kernel_proofs", None) or ProofCache(None, None)
            step = draft_step.Step(text, geometry, proofs)
            object.__setattr__(rt, "_mtplx_dense_round_step", step)
        native = runtime.native_module().DenseMTP(plan.ids_np.tolist(), plan.vocab_rows, list(stops), prompt)
        return cls(native, step, policy, tokens, single, streaming), None

    def __init__(self, native, step, policy, tokens, single, streaming):
        self.native = native
        self.step = step
        self.policy = policy
        self.tokens = tokens
        self.single = single
        self.streaming = streaming
        self.seen = 0
        self.checks = {}
        self.lengths = Counter()
        self.exits = Counter()
        self.records = []
        self.executed = 0

    def prepare(self):
        self.records = []
        self.depth = self.native.prepare(self.tokens[self.seen:], _policy_state(self.policy))
        self.seen = len(self.tokens)
        return self.depth

    def publish_policy(self, event, depth, accepted, margin, top):
        """Mirror the decisions for later stock rounds and request diagnostics."""
        decision = self.policy.should_continue_after_draft(
            drafted_depth=2, max_depth=3, draft_metrics={"top2_margin": margin, "top1_prob_topk": top},
        )
        if decision["continue"] != (depth == 3):
            raise runtime.ReplayLost("failed:dense adaptive width mismatch")
        if depth == 2:
            event["gated_stop_depth"] = depth
            event["policy_stop"] = decision
        else:
            self.policy.should_continue_after_draft(drafted_depth=3, max_depth=3, draft_metrics={})
        event["policy"] = self.policy.observe(attempted_depth=depth, accepted_depths=accepted)

    def prove_draft(self, lane, entry, inputs, extent):
        """Use the exact chain's loaded-head comparison, including recursive picks and K/V."""
        from ..attention_context import attention_phase, model_forward_kind
        from ..graphbank import dense_attention_class
        from ..kernels import draft_step, proposal_chain

        step, plan = self.step, lane.plan
        depth = self.depth
        contract = (lane.order, lane.draft_variant, depth, plan.rows, plan.vocab_rows,
                    plan.top_k, plan.temperature, plan.top_p, lane.draft_rope_delta is not None)
        binding, checks = step.qualification("dense_round", lane.head, lane.project, contract)
        self.checks = checks
        classes = (dense_attention_class(extent),) * depth

        def qualify():
            if not draft_step._room_for(6 * (entry.keys.nbytes + entry.values.nbytes) + 4 * depth * plan.rows):
                return None, "draft proof memory"
            extents = (extent,) * depth
            candidate = proposal_chain._body(step, plan, lane.project, extents, lane.order, lane.draft_variant)
            # The caller is inside target verification. The stock draft runs
            # outside it: decode_verify changes BF16 attention_gate to a
            # fused sigmoid, whereas the draft uses the eager sigmoid table.
            with attention_phase(None), model_forward_kind(None):
                return proposal_chain._qualify(
                    step, lane.rt, entry, lane.head, plan, [None] * depth, inputs, extents,
                    lane.order, lane.draft_variant, candidate, checks, classes,
                )

        ok, why = draft_step.check_once(checks, classes, qualify)
        return binding, None if ok else str(why)

    def runner(self, draws, first_leaf, rotary, max_rows, limit, windows):
        banks = [w[0] for w in windows]

        def run(engine, program, inputs, extra_refs):
            # A bit-identical device recording alone cannot qualify a host
            # read that was declined on a tie, or didn't reach its first use.
            if not self.checks.get("confirmed_read"):
                return None, "dense_read_unconfirmed", 0, None
            # A lost replay may already have overwritten live KV. It is never
            # safe to run a second implementation after an unknown failure.
            try:
                reason, outputs, records, runs, stats = engine._native.dense_replay(
                    program.native, inputs, self.native, draws, self.depth, first_leaf, rotary,
                    max_rows, limit, banks, self.streaming, engine._program_split(program), extra_refs,
                    *engine._form(program), engine.min_run,
                )
                if reason.startswith("failed:"):
                    raise runtime.ReplayLost(reason)
                if not runs:
                    return None, reason or "empty_dense_replay", 0, None
                if reason:
                    self.exits[reason] += 1
                # A rejected first round can return relocated K/V banks.
                # Its other outputs are speculative and must not be committed.
                if (
                    (records and not outputs)
                    or (not records and (not reason or runs != 1))
                    or (outputs and len(outputs) != len(program.ir.outputs))
                ):
                    raise runtime.ReplayLost("failed:incomplete dense replay")
                self.records = records
                self.seen += sum(r[1] + 1 for r in records)
                self.lengths[len(records)] += 1
                self.executed += runs
                return outputs, "", runs, stats
            except runtime.ReplayLost:
                raise
            except Exception as exc:
                raise runtime.ReplayLost(f"failed:dense replay: {exc}") from exc

        return run

    def report(self):
        committed = sum(n * calls for n, calls in self.lengths.items())
        return {
            "executor_calls": sum(self.lengths.values()),
            "executed_rounds": self.executed,
            "committed_rounds": committed,
            "rounds_per_call": dict(self.lengths),
            "native_continuations": sum((n - 1) * c for n, c in self.lengths.items() if n > 1),
            "rollback_reasons": dict(self.exits),
        }
