"""Copy native GDN pages without materializing a batch of FP32 recurrent states."""

import triton
import triton.language as tl


@triton.jit
def _copy_state(state, source, slots, source_stride: tl.constexpr, page_stride: tl.constexpr,
                elements: tl.constexpr, pages: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.program_id(1)
    dst = tl.load(slots + lane).to(tl.int64)
    src = tl.load(source + lane * source_stride).to(tl.int64)
    if (dst == 0) | (dst == src):
        return
    if (src <= 0) | (src >= pages) | (dst < 0) | (dst >= pages):
        return
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < elements
    values = tl.load(state + src * page_stride + offsets, mask=mask, other=0)
    tl.store(state + dst * page_stride + offsets, values, mask=mask)


def copy_state(state, source, slots):
    # The conv page may be transposed; only its physical span matters for a byte-for-byte copy.
    page = state[0]
    if not (page.is_contiguous() or (page.ndim == 2 and page.t().is_contiguous())):
        raise ValueError("MTP requires dense native GDN pages")
    block = 512
    _copy_state[(triton.cdiv(page.numel(), block), slots.numel())](
        state, source, slots, source.stride(0), state.stride(0), page.numel(), state.shape[0], block,
    )
