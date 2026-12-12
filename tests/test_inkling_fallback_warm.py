"""Exercise the startup scheduler without loading a pack or dispatching Metal."""

from types import SimpleNamespace

import mlx.core as mx

from mtplx.models.inkling.fast import round_program as rp


def test_only_attached_block_drafter_defers_intermediate_extra_modes(monkeypatch):
    with mx.stream(mx.cpu):
        rt = SimpleNamespace(
            model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=mx.zeros((256, 4)))),
            drafter=object(), trunk_entries=0, dflash2=object(), dflash2_verifier=object(),
        )
        seen = []
        served = SimpleNamespace(
            packet=mx.zeros((1,)), rows=[], features=[], native=True, pending=SimpleNamespace(deltas=[]),
        )

        def serve(_rt, _anchor, _cache, k, *, temperature, filters=None, **kw):
            mode = "greedy" if temperature == 0 else "filtered" if filters is not None else "sampled"
            seen.append((mode, k))
            return served

        monkeypatch.setattr(rp.engine_runtime, "mode", lambda: "1")
        monkeypatch.setattr(rp.engine_runtime, "available", lambda: True)
        monkeypatch.setattr(rp.engine_site, "_synthetic_cache", lambda *a: [])
        monkeypatch.setattr(rp, "_synthetic_draft_cache", lambda *a: [])
        monkeypatch.setattr(rp, "DecodeState", lambda *a: SimpleNamespace(prepare=lambda: None))
        monkeypatch.setattr(rp, "site", lambda _: SimpleNamespace(report=lambda: {}))
        monkeypatch.setattr(rp, "serve", serve)
        monkeypatch.setattr(rp, "_TIMING_PASSES", 0)
        all_depths = list(range(1, 8))
        for attached, verifier in ((True, True), (True, False), (False, False)):
            rt.dflash2 = object() if attached else None
            rt.dflash2_verifier = object() if verifier else None
            seen.clear()
            report = rp.warm(rt)
            extras = [1, 7] if attached and verifier else all_depths
            assert seen == [("sampled", k) for k in all_depths] + [
                (mode, k) for mode in ("filtered", "greedy") for k in extras
            ]
            assert report.get("deferred_extra_widths", []) == sorted(set(all_depths) - set(extras))
