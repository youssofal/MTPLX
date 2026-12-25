"""What a start checks before it is ready, and what it leaves alone."""

from mtplx.kernels import launch_cuts


def test_a_qwen4_start_leaves_the_dense_packs_kernels_alone(monkeypatch):
    launch_cuts.load_all()
    asked = []
    monkeypatch.setattr(launch_cuts, "on_gpu", lambda: True)
    monkeypatch.setattr(launch_cuts, "_VERDICT", {})
    monkeypatch.setattr(launch_cuts, "_PROBES", {name: lambda name=name: asked.append(name) for name in launch_cuts.CUTS})
    launch_cuts.prove_all()
    assert "qsa_rows_attend" in asked and not launch_cuts.DENSE_TRUNK & set(asked)
    # A dense pack still proves its own on first use, and a renamed cut cannot fall out of the list unseen.
    assert all(launch_cuts.serves(name) for name in sorted(launch_cuts.DENSE_TRUNK))
    assert launch_cuts.DENSE_TRUNK <= set(asked)
