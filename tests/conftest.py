"""Suite-wide isolation from the developer machine's live MTPLX state.

Without these guards the suite is machine-dependent: a daemon left running
by the macOS app would make ``mtplx start`` flows offer attach prompts, the
real ``~/Library/Application Support/MTPLX/settings.json`` would inject
"same as the app" options, and the real ``~/.mtplx/models`` cache would
change picker numbering. Tests that exercise those features explicitly
override these variables with their own fixtures.
"""

from __future__ import annotations

import os
import sys

import pytest


def pytest_configure(config):
    # A leaked MTPLX_UPDATE_GOLDENS=1 turns every golden test into a
    # write-then-return no-op and the suite reports green with zero
    # verification. Regeneration is a deliberate local act: run it as
    # MTPLX_UPDATE_GOLDENS=1 MTPLX_UPDATE_GOLDENS_ACK=yes pytest ...
    if os.environ.get("MTPLX_UPDATE_GOLDENS") and not os.environ.get(
        "MTPLX_UPDATE_GOLDENS_ACK"
    ):
        raise pytest.UsageError(
            "MTPLX_UPDATE_GOLDENS is set: golden tests would silently skip "
            "comparison. Unset it, or acknowledge regeneration explicitly "
            "with MTPLX_UPDATE_GOLDENS_ACK=yes."
        )
    # Before the native module loads: a host read that fails inside a trace
    # then raises instead of corrupting CPython (only the suite sets this).
    os.environ.setdefault("MTPLX_MLX_BUFFER_GUARD", "1")
    # Unit tests must never alter live host fan hardware (Law 5).
    os.environ.setdefault("MTPLX_THERMALFORGE_FORBID_LIVE", "1")
    _drop_operator_switches()
    _load_test_engine()


def _load_test_engine():
    # The native engine module for the tests that count launches and replay programs comes in
    # under INKLING_TEST_ENGINE (MTPLX_NATIVE_ENGINE_MODULE is dropped with the switches above).
    # It loads here, before any test module is imported, because the engine learns a kernel's name
    # only when MLX compiles it after the module is loaded: a kernel built earlier (another file's
    # first call in the same session) is traced without its name, counted as MLX's own launch, and
    # refused by every program. A path that does not load stops the run instead of letting the
    # launch tests skip.
    path = os.environ.get("INKLING_TEST_ENGINE", "").strip()
    if not path:
        return
    os.environ["MTPLX_NATIVE_ENGINE_MODULE"] = path
    from mtplx.engine import runtime as engine_runtime

    if not engine_runtime.available():
        raise pytest.UsageError(
            f"INKLING_TEST_ENGINE={path} did not load: {engine_runtime.unavailable()}"
        )


# A test that skips because the engine is absent, in a run that named the engine: the gate it guards
# (launch counts, replays) did not run, so the run must not read green.
_ENGINE_SKIP = ("native engine", "engine module", "INKLING_TEST_ENGINE", "module_missing")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if not (report.skipped and os.environ.get("INKLING_TEST_ENGINE", "").strip()):
        return
    reason = str(report.longrepr[2] if isinstance(report.longrepr, tuple) else report.longrepr)
    if any(mark in reason for mark in _ENGINE_SKIP):
        report.outcome = "failed"
        report.longrepr = f"skipped for want of the engine although INKLING_TEST_ENGINE was given: {reason}"


# Variables that steer the suite itself (opt-in QA arms, artifacts to check,
# local model paths, golden regeneration) rather than MTPLX. Everything else
# under MTPLX_ is a runtime switch and is dropped before collection.
_SUITE_VARIABLES = frozenset(
    {
        "MTPLX_UPDATE_GOLDENS",
        "MTPLX_UPDATE_GOLDENS_ACK",
        # The suite's own C boundary on MLX's buffer slot (set below; see
        # native/bindings/module.mm): failing tracer reads raise in Python.
        "MTPLX_MLX_BUFFER_GUARD",
        # Prevents any test from invoking live thermalforge hardware commands.
        "MTPLX_THERMALFORGE_FORBID_LIVE",
        "MTPLX_TEST_BASELINE",
        "MTPLX_TEST_TOKENIZER_DIR",
        "MTPLX_RUN_LIVE_E2E_GPU",
        "MTPLX_TEST_4B_MODEL_PATH",
        "MTPLX_TEST_4B_VISION_PATH",
        "MTPLX_TEST_27B_MODEL_PATH",
        "MTPLX_TEST_35B_MODEL_PATH",
        "MTPLX_TEST_INKLING_MODEL_PATH",
        # These select the executable under test and the directory that owns
        # its proof artifacts. Neither asks a kernel to serve.
        "MTPLX_NATIVE_ENGINE_MODULE",
        # The safety kit already holds the process-wide GPU lock. Clearing
        # its ownership marker deadlocks re-entrant Metal test fixtures.
        "MTPLX_GPU_LOCK_HELD",
        "MTPLX_KERNEL_PROOF_DIR",
        "MTPLX_RUN_LONG_CONTEXT_QA",
        "MTPLX_RUN_COMPACT_LAW",
        "MTPLX_NORMSCAN_MODEL_DIR",
        "MTPLX_NORMSCAN_EXTRA",
        "MTPLX_LONG_CONTEXT_QA_ARTIFACT",
        "MTPLX_QA_BURST_BASELINE",
        "MTPLX_RUN_32K_MEMORY_QA",
        "MTPLX_32K_QA_MODEL",
        "MTPLX_DSV4_MTP_MODEL",
        "MTPLX_PREFILL_TPS_ARTIFACT",
        "MTPLX_PREFILL_TPS_REQUIRE_FULL",
        "MTPLX_SSE_DUMP",
        "MTPLX_LIVE_HF_CATALOG_TEST",
        # The M1-M4 rehearsal runs the suite on the fallback routes on
        # purpose: MLX_METAL_GPU_ARCH=applegpu_g16s plus this switch is the
        # release gate's rehearsal subset, which dropping it would turn into
        # a second run of the M5 routes.
        "MTPLX_FORCE_GPU_FAMILY_FALLBACK",
    }
)

_dropped_switches: list[str] = []


def _drop_operator_switches():
    # An operator who runs the suite from the shell they serve from carries
    # their lane switches into it (MTPLX_SEGMENTED_KV=1, MTPLX_NAX_VERIFY=1,
    # chunk sizes, ...). Tests pin the defaults, and code that reads a switch
    # at import or caches it would keep the operator's value even under a
    # per-test monkeypatch, so the switches leave the process before any
    # test module is imported. Tests that exercise a switch set it themselves.
    for name in sorted(os.environ):
        if name.startswith("MTPLX_") and name not in _SUITE_VARIABLES:
            _dropped_switches.append(name)
            del os.environ[name]


def pytest_report_header(config):
    if _dropped_switches:
        return "ignored MTPLX switches from the environment: " + ", ".join(
            _dropped_switches
        )
    return None


@pytest.fixture(autouse=True, scope="module")
def _a_file_leaves_nothing_to_the_next(request):
    """The release gate runs every file in one process.

    MLX keeps freed buffers for the next one of their size, by default up to most of the Mac's memory: a third of the
    files alone would pile up 70 GB. And what the row table of a loaded model may keep in memory stays decided until
    another model is loaded: the tests of a small Mac's default then got the answer for that model.

    What a loaded model installs goes back too: the compiled engine's idle memory (a later request's bill counted it),
    the proven hyper-connection read (a later test on the CPU got the GPU's kernel) and the repaired ``ArraysCache``
    (models imported before it hold the old class). So does MLX's device, and the file that moved it fails: a fixture of
    a whole file runs before any guard of a single test, and every later file ran without the GPU, its GPU tests red, or
    green for nothing.
    """

    mlx_core = sys.modules.get("mlx.core")
    device = mlx_core.default_device() if mlx_core is not None else None
    caches = sys.modules.get("mlx_lm.models.cache")
    arrays_cache = getattr(caches, "ArraysCache", None)
    yield
    engine = sys.modules.get("mtplx.engine.runtime")
    if engine is not None:
        engine.release_idle_temporaries()
    hc_read = sys.modules.get("mtplx.kernels.hc_verify_read")
    if hc_read is not None:
        hc_read.reset_state()
    repaired = getattr(caches, "ArraysCache", None)
    if repaired is not arrays_cache:
        for name, module in list(sys.modules.items()):
            if name.startswith("mlx_lm.") and getattr(module, "ArraysCache", None) is repaired:
                module.ArraysCache = arrays_cache
    left = None
    mlx_core = sys.modules.get("mlx.core")
    if mlx_core is not None:
        if device is not None and mlx_core.default_device() != device:
            left = mlx_core.default_device()
            mlx_core.set_default_device(device)
        mlx_core.clear_cache()
    row_table = sys.modules.get("mtplx.ple_row_gather")
    if row_table is not None:
        row_table.clear_active_ple_pin_decision()
    if left is not None:
        pytest.fail(f"{request.node.nodeid} left MLX on {left} and began on {device}: put the device back")


@pytest.fixture(autouse=True)
def _process_state_does_not_outlive_its_test():
    """Every test starts from the process state a fresh worker gives it.

    Several kinds of state outlived the test that changed them, so a later test
    in the same worker ran another lane than the one it names (the tier-1
    gate of 12 Nov 2026, ``-n 8 --dist loadfile``: four failures, each passing
    alone, a different set from run to run):

    * the environment, where code under test writes ``os.environ`` itself
      (the CLI and the server apply a model family's runtime environment);
    * the hot-path flags read once from it: ``refresh_env_flags`` re-reads
      them on purpose when that environment is applied, so a test that did
      it under a patched environment left the frozen copies armed after the
      patch was undone (the verify glue stayed armed for every later test,
      ``VerifyGlueContractError`` in tests that never install it);
    * the fixed-M4 lane's process-wide verdicts: proven, retired, and the
      narrow widths a request came back to (a later test then traced a
      two-row step from its first round and counted one trace too many);
    * the process-wide prefill and S-Mode counters: a generation in one test left
      them filled, and a later test's ``/health`` read them in place of its
      own session's steps;
    * the settings a start named itself (``profiles.start_env``);
    * MLX's default device: a test that fakes ``mx.set_default_device`` also
      fakes it for the fixture that had moved its file to the CPU, so the way
      back never happened and every later file ran on the CPU: its GPU tests
      failed there, or passed without a GPU.

    ``_hermetic_mtplx_state`` asks for it before ``monkeypatch``, so it is set
    up first and torn down last (pytest takes fixtures by name, not in the
    order of this file): by then the test's patches are undone and what is put
    back here is what the test found.

    MLX's global random generator is the one piece of state a fresh worker
    does not fix: MLX seeds it from the clock at import, and 131 test files
    reseed it. A test that builds a random model without a seed of its own
    got other weights from run to run and from order to order
    (``test_deepseek_v4_moe_tail``'s K3 repair test fails for 4 of 40 seeds,
    the gate of 12 Nov on 739d2371 drew one of them). Every test starts from
    seed 0 instead; a test that seeds for itself is unchanged.
    """

    saved = dict(os.environ)
    mlx_core = sys.modules.get("mlx.core")
    if mlx_core is not None:
        mlx_core.random.seed(0)
        device = mlx_core.default_device()
    yield
    if mlx_core is not None:
        mlx_core.set_default_device(device)
    if os.environ != saved:
        for name in [name for name in os.environ if name not in saved]:
            del os.environ[name]
        for name, value in saved.items():
            if os.environ.get(name) != value:
                os.environ[name] = value
    runtime_options = sys.modules.get("mtplx.runtime_options")
    if runtime_options is not None:
        runtime_options.refresh_env_flags()
    graphbank = sys.modules.get("mtplx.graphbank")
    if graphbank is not None:
        graphbank.reset_fixed_m4_process_state()
    sites = sys.modules.get("mtplx.engine.sites")
    if sites is not None:
        sites.reset_prefill_steps()
    smode = sys.modules.get("mtplx.smode.profile")
    if smode is not None:
        smode.reset_smode_telemetry()
    profiles = sys.modules.get("mtplx.profiles")
    if profiles is not None:
        profiles.start_env.clear()


@pytest.fixture(autouse=True)
def _hermetic_mtplx_state(_process_state_does_not_outlive_its_test, monkeypatch, tmp_path_factory):
    isolated = tmp_path_factory.mktemp("hermetic-mtplx")
    monkeypatch.setenv("MTPLX_START_ATTACH_PROBE", "off")
    monkeypatch.setenv(
        "MTPLX_APP_SETTINGS_PATH", str(isolated / "app-settings.json")
    )
    monkeypatch.setenv("MTPLX_MODEL_DIR", str(isolated / "models"))
    monkeypatch.setenv("HF_HOME", str(isolated / "hf"))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.setenv("MTPLX_KERNEL_PROOF_DIR", str(isolated / "kernel-proofs"))
    # The list of kernels checked on this Mac holds 512 entries: a run of the
    # suite pushed the installed app's own out of ~/.mtplx/cache, and its next
    # start checked every kernel again.
    monkeypatch.setenv(
        "MTPLX_KERNEL_SELFCHECK_CACHE_PATH", str(isolated / "kernel_selfchecks.json")
    )
    # `mtplx start` saves its setup to ~/.mtplx/quickstart.json and offers it
    # again on the next start; a test that reaches save_state without its own
    # path must not rewrite the developer's.
    monkeypatch.setenv("MTPLX_QUICKSTART_STATE", str(isolated / "quickstart.json"))
    # A real ~/.mtplx/config.toml outranks MTPLX_MODEL_DIR: its `model` changed
    # the default-model and bench dry runs, and its `model_dir` sent forge
    # builds into the user's real model cache. Tests that exercise the config
    # set their own MTPLX_CONFIG.
    monkeypatch.setenv("MTPLX_CONFIG", str(isolated / "config.toml"))
    # A server the suite builds with default arguments opens the SSD session
    # bank at MTPLX_SSD_SESSION_CACHE_DIR, ~/.mtplx/session-bank by default:
    # the developer's real bank, which a running daemon may be writing and
    # which the cold tier reconciles when it opens. pytest_configure drops an
    # operator's MTPLX_SSD_SESSION_CACHE=off with the other switches, so the
    # directory itself is scratch.
    monkeypatch.setenv("MTPLX_SSD_SESSION_CACHE_DIR", str(isolated / "session-bank"))
    # Synthetic server requests must not enter a live user's trace history.
    monkeypatch.setenv("MTPLX_REQUEST_LOG_JSONL", str(isolated / "requests.jsonl"))
    monkeypatch.setenv("MTPLX_FLIGHT_RECORDER", str(isolated / "flight.jsonl"))
    # The suite must never touch the developer's real OpenCode config. On
    # 2026-09-03 a full `pytest tests/` run rewrote
    # ~/.config/opencode/opencode.json mid-run with a fixture model id
    # (`mtplx-qwen38-27b-optimized-speed` as the only mtplx model), and every
    # `opencode run -m mtplx/mtplx-flash-next-optimized-speed` on the machine
    # failed with "Model not found" until the file was repaired by hand.
    # Tests that exercise the config writer set their own path; everyone
    # else writes into this scratch file.
    monkeypatch.setenv("MTPLX_OPENCODE_CONFIG", str(isolated / "opencode.json"))
    # Pi's models.json and the extensions MTPLX installs beside it get the
    # same treatment: ~/.pi/agent is never written by the suite. So do the
    # OpenCode Desktop stores the OpenCode writer and launcher edit on macOS.
    monkeypatch.setenv("MTPLX_PI_MODELS_JSON", str(isolated / "pi" / "models.json"))
    # Claude Code's MTPLX settings file and the Terminal scripts that open
    # Claude Code and Codex: never ~/.mtplx/clients or ~/.mtplx/handoffs.
    monkeypatch.setenv("MTPLX_AGENT_CLIENTS_DIR", str(isolated / "agent-clients"))
    monkeypatch.setenv(
        "MTPLX_OPENCODE_DESKTOP_SETTINGS_STORE", str(isolated / "opencode-desktop.dat")
    )
    monkeypatch.setenv(
        "MTPLX_OPENCODE_DESKTOP_APP_SUPPORT", str(isolated / "opencode-desktop")
    )
    # The system memory guard reads how much memory the kernel can still hand
    # out. On a developer machine that figure depends on what else is open,
    # so the suite sees "unknown" (the guard takes no action) unless a test
    # installs its own reading.
    import mtplx.system_memory as system_memory

    monkeypatch.setattr(system_memory, "_reader", lambda: None)
    for name in (
        "MTPLX_SYSTEM_MEMORY_GUARD",
        "MTPLX_SYSTEM_MEMORY_ABORT_FLOOR_BYTES",
        "MTPLX_SYSTEM_MEMORY_SHED_FLOOR_BYTES",
        "MTPLX_SYSTEM_MEMORY_REHEARSAL_AVAILABLE_BYTES",
        # The server writes the budget into os.environ at startup, so a test
        # that boots it with --memory-budget would size every later test's
        # session bank against that budget instead of the machine's RAM.
        "MTPLX_MEMORY_BUDGET",
        # Same for --allow-swap: a leaked value would switch it on for every
        # later server the suite boots.
        "MTPLX_ALLOW_SWAP",
    ):
        monkeypatch.delenv(name, raising=False)
    # `mtplx doctor` reads the app's failed-start report (#504). A developer
    # whose own app once failed to start must not get a different doctor
    # result from the suite than CI does.
    monkeypatch.setenv(
        "MTPLX_START_FAILURE_REPORT", str(isolated / "last-failed-start.log")
    )
    # /health reports a one-shot receipt of the first verify attention that
    # split its query heads, kept in the module for the life of the process.
    # A test that reads the receipts of an empty server must not see the one
    # an earlier test's forward left behind (the engine and prefill tests run
    # such forwards before the health tests in a full run).
    qwen4_exp = sys.modules.get("mtplx.models.qwen4_exp")
    if qwen4_exp is not None:
        qwen4_exp.reset_verify_sdpa_head_chunk_engagement()


@pytest.fixture
def legacy_rewrites(monkeypatch):
    """Run one test under the full legacy agent-rewrite machinery.

    #282 made the serving endpoints passthrough by default; tests that pin
    the opt-in machinery itself (compaction forms, heuristic drops/strips,
    toolset filtering, steering contracts, injected hints) request this
    fixture and keep their historical assertions unchanged.
    """
    monkeypatch.setenv("MTPLX_AGENT_REWRITES", "on")
