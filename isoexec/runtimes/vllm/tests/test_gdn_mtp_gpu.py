"""Compare one captured MTP graph against serial target decode on changing native pages."""

from types import SimpleNamespace

import pytest
import torch

from isoexec.ops._testing import bitwise_equal
from isoexec.ops.gdn.shared.gdn_recurrent_state import RecurrentGDN
from isoexec.runtimes.vllm.gdn_engine_patch import recurrent_core


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (9, 10),
                    reason="requires Hopper or Blackwell")
@torch.no_grad()
def test_mtp_graph_replays_ragged_prefixes_and_padding(monkeypatch):
    monkeypatch.setenv("ISOEXEC_GDN_KERNEL", "recurrent")
    monkeypatch.setenv("ISOEXEC_GDN_NATIVE_KERNELS", "1")
    monkeypatch.setenv("ISOEXEC_GDN_NATIVE_STATE", "1")
    generator = torch.Generator(device="cuda").manual_seed(31)
    dim = (2 * 4 + 12) * 128

    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=generator).bfloat16()

    def ids(values):
        return torch.tensor(values, device="cuda", dtype=torch.int32)

    weights = dict(conv_weight=rand(dim, 4), conv_bias=None, A_log=rand(12), dt_bias=rand(12))

    def pool():
        return RecurrentGDN(capacity=9, num_k_heads=4, num_v_heads=12, head_k_dim=128, head_v_dim=128,
                            conv_state=rand(9, 3, dim).transpose(1, 2),
                            ssm_state=rand(9, 12, 128, 128).float(), **weights)

    actual, reference = pool(), pool()
    x, a, b = rand(8, dim), rand(8, 12), rand(8, 12)
    md = SimpleNamespace(num_prefills=0, num_decodes=0, num_actual_tokens=8, num_spec_decodes=2,
                         spec_sequence_masks=ids([1, 1]), spec_state_indices_tensor=ids([[0] * 4] * 2),
                         num_accepted_tokens=ids([4, 4]), spec_query_start_loc=ids([0, 4, 8]),
                         spec_token_indx=ids(list(range(8))))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            recurrent_core(actual, md, x, a, b)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = recurrent_core(actual, md, x, a, b)

    for blocks, accepted, lengths in (
        ([[1, 2, 3, 4], [5, 6, 7, 8]], [1, 4], [4, 4]),
        ([[5, 6, 7, 8], [1, 2, 3, 4]], [2, 3], [1, 3]),
        ([[1, 2, 3, 4], [0, 0, 0, 0]], [2, 1], [4, 0]),
    ):
        reference.conv_state.copy_(actual.conv_state)
        reference.ssm_state.copy_(actual.ssm_state)
        md.spec_state_indices_tensor.copy_(ids(blocks))
        md.num_accepted_tokens.copy_(ids(accepted))
        md.spec_query_start_loc.copy_(ids([0, lengths[0], sum(lengths)]))
        expected = torch.zeros_like(result)
        token = 0
        for pages, keep, length in zip(blocks, accepted, lengths, strict=True):
            src = pages[keep - 1]
            for dst in pages[:length]:
                for state in (reference.conv_state, reference.ssm_state):
                    state[dst].copy_(state[src])
                row = slice(token, token + 1)
                expected[row] = reference.decode(ids([dst]), x[row].clone(), a[row], b[row])
                src = dst
                token += 1
        graph.replay()
        assert bitwise_equal(result, expected)
        assert bitwise_equal(actual.conv_state, reference.conv_state)
        assert bitwise_equal(actual.ssm_state, reference.ssm_state)
