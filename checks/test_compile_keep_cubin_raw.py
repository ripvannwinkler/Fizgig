"""The k2_breasts_2 resumes (2026-12-23) logged, once per INT8 static kernel,

    Failed to reload cubin file statically launchable autotuner ...
    RuntimeError: ('Cubin file saved by TritonBundler not found at %s', ...)

on every restart. The fx_graph_cache bundle did contain the .cubin files, but
the per-kernel directory in /tmp/torchinductor_chris held only its two .json
files, so TritonBundler.read_and_emit bailed ("directory is non-empty") and
never re-emitted them; and prepare_for_caching had dropped cubin_raw, so
reload_cubin_path had nothing to rehydrate from. init_compile keeps the raw
bytes, so a cached static kernel reloads regardless of the directory state.
"""
import torch
import torch._inductor.config

from fizgig.modules.compile_util import init_compile


def test_init_compile_keeps_static_cubin_raw():
    before = getattr(torch._inductor.config, "keep_static_cubin_raw", None)
    try:
        init_compile()
        assert torch._inductor.config.keep_static_cubin_raw is True
    finally:
        if before is not None:
            torch._inductor.config.keep_static_cubin_raw = before
