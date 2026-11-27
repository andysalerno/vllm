# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


def supported_arch() -> bool:
    """Whether the ROCm Inkling2 implementation runs on this GPU: gfx942
    (CDNA3), gfx950 (CDNA4), or RDNA4 (gfx1200, gfx1201)."""
    from vllm.platforms.rocm import on_gfx942, on_gfx950, on_rdna4

    return on_gfx942() or on_gfx950() or on_rdna4()
