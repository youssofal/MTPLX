"""IOReport scalar energy counters verified for the macOS 27 T6050 driver."""

import ctypes as ct
import os
import platform
import plistlib

_COUNTERS = {
    0x10D3AB60BB: "CPU Energy",
    0x1927CD4CE5: "GPU Energy",
    0x09958CFDA5: "Package Energy",
}
_SCALAR_POWER = 0x100020001  # One simple integer, power category, one element.


def _bind(fn, result, *args):
    fn.restype, fn.argtypes = result, args
    return fn


def own_cpu_joules() -> float | None:
    """CPU energy this process has used, by the kernel's own account."""
    usage = (ct.c_uint64 * 64)()  # struct rusage_info_v6 has 58 words, ri_energy_nj is word 42
    failed = ct.CDLL(None).proc_pid_rusage(os.getpid(), 6, usage)
    return None if failed else usage[42] * 1e-9


def _driver_id(sampler) -> int:
    io = ct.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
    port, ref = ct.c_uint32, ct.c_void_p
    match = _bind(io.IOServiceMatching, ref, ct.c_char_p)
    find = _bind(io.IOServiceGetMatchingService, port, port, ref)
    release = _bind(io.IOObjectRelease, ct.c_int, port)
    prop = _bind(io.IORegistryEntryCreateCFProperty, ref, port, ref, ref, port)
    get_id = _bind(io.IORegistryEntryGetRegistryEntryID, ct.c_int, port, ct.POINTER(ct.c_uint64))
    query = match(b"AppleCLPC")
    service = find(0, query) if query else 0
    if not service:
        return 0
    key = bundle = None
    try:
        key = sampler._cf_str("CFBundleIdentifier")
        bundle = prop(service, key, None, 0) if key else None
        if sampler._py_str(bundle) != "com.apple.driver.AppleT6050CLPC":
            return 0
        ident = ct.c_uint64()
        return ident.value if get_id(service, ct.byref(ident)) == 0 else 0
    finally:
        if bundle:
            sampler._cf.CFRelease(bundle)
        if key:
            sampler._cf.CFRelease(key)
        release(service)


def clpc_channels(sampler) -> tuple[int, int | None]:
    """Return the matched registry ID and an owned channel dictionary."""
    if platform.mac_ver()[0].partition(".")[0] != "27":
        return 0, None
    driver = _driver_id(sampler)
    if not driver:
        return 0, None
    cf, ior, ref = sampler._cf, sampler._ior, ct.c_void_p
    _bind(ior.IOReportChannelGetDriverID, ct.c_uint64, ref)
    _bind(ior.IOReportChannelGetChannelID, ct.c_uint64, ref)
    _bind(ior.IOReportChannelGetFormat, ct.c_int, ref)
    make_data = _bind(cf.CFDataCreate, ref, ref, ct.c_char_p, ct.c_long)
    decode = _bind(cf.CFPropertyListCreateWithData, ref, ref, ref, ct.c_ulong, ref, ref)
    channels = [
        {
            "DriverID": driver,
            "DriverName": "AppleCLPC",
            "IOReportGroupName": "CLPC",
            "LegendChannel": [ident, _SCALAR_POWER, name],
        }
        for ident, name in _COUNTERS.items()
    ]
    blob = plistlib.dumps({"IOReportChannels": channels}, fmt=plistlib.FMT_BINARY)
    data = make_data(None, blob, len(blob))
    if not data:
        return 0, None
    try:
        return driver, decode(None, data, 1, None, None)
    finally:
        cf.CFRelease(data)


def clpc_joules(cf, ior, array, driver: int) -> dict[str, float]:
    """Reject partial samples. The descriptors supply local names and no unit."""
    if cf.CFArrayGetCount(array) != len(_COUNTERS):
        return {}
    values = {}
    for index in range(len(_COUNTERS)):
        elem = cf.CFArrayGetValueAtIndex(array, index)
        if not elem or ior.IOReportChannelGetDriverID(elem) != driver:
            return {}
        name = _COUNTERS.get(ior.IOReportChannelGetChannelID(elem))
        if not name or name in values or ior.IOReportChannelGetFormat(elem) != 1:
            return {}
        raw = ior.IOReportSimpleGetIntegerValue(elem, 0)
        if raw < 0:
            return {}
        values[name] = raw * 1e-9
    return values
