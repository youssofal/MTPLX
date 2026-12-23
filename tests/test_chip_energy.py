"""CPU-only checks for whole-chip IOReport accounting."""

from operator import getitem, itemgetter
from types import SimpleNamespace

from mtplx.server.openai import _IOReportEnergySampler


def test_package_includes_components_and_invalid_deltas_keep_baseline():
    gpu = (7, 0x1927CD4CE5, 1, 2_000_000_000)
    cpu = (7, 0x10D3AB60BB, 1, 3_000_000_000)
    package = (7, 0x09958CFDA5, 1, 8_000_000_000)
    valid = [gpu, cpu, package]
    rows = {1: [gpu, cpu]}
    sampler = _IOReportEnergySampler()
    sampler._initialized = True
    sampler._cf = SimpleNamespace(
        CFRelease=lambda ref: None,
        CFDictionaryGetValue=lambda sample, key: rows[sample],
        CFArrayGetCount=len,
        CFArrayGetValueAtIndex=getitem,
    )

    def subscribe(_, channels, out, *args):
        out._obj.value = 5
        return 6

    sampler._ior = SimpleNamespace(
        IOReportCreateSubscription=subscribe,
        IOReportCreateSamples=lambda *_: max(rows),
        IOReportCreateSamplesDelta=lambda prev, now, _: now,
        IOReportChannelGetDriverID=itemgetter(0),
        IOReportChannelGetChannelID=itemgetter(1),
        IOReportChannelGetFormat=itemgetter(2),
        IOReportSimpleGetIntegerValue=lambda elem, _: elem[3],
    )
    assert not sampler._subscribe_locked(4, driver=7)
    assert sampler.energy_basis == "energy_model"
    rows[1] = valid
    assert sampler._subscribe_locked(4, driver=7)
    assert sampler.energy_basis == "clpc_package"
    for bad in ([], [cpu], [(8, *package[1:])], [(*package[:3], -1)], [(*package[:2], 2, 1)]):
        rows[2] = [gpu, cpu, *bad]
        assert sampler.sample_cumulative_breakdown() == (False, None, None)
        assert sampler._prev_sample == 1
    rows[2] = valid
    assert sampler.sample_cumulative_breakdown() == (True, 2.0, 8.0)
    assert sampler._cumulative_cpu_joules == 3.0
