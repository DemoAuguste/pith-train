"""Portable NPU fallbacks for EP dispatch metadata and expert token scatter."""

import pytest
import torch


@pytest.fixture(scope="module")
def npu():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    torch.npu.set_device(0)
    return torch.device("npu:0")


def reference_send(topk, ep, epr):
    m, k = topk.shape
    flat = topk.reshape(-1)
    idxs = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=ep * epr)
    visit = torch.zeros(m, ep, dtype=torch.bool)
    visit.scatter_(1, topk // epr, True)
    dedup = visit.sum(0)
    position = visit.long().cumsum(0) - 1
    return dict(
        tokens_per_ep_rank=counts.view(ep, epr).sum(1),
        dedup=dedup,
        dispatch=visit.T.nonzero()[:, 1],
        idxs=idxs,
        expand=position[idxs // k, flat[idxs] // epr],
        send_meta=torch.cat([counts.view(ep, epr), dedup[:, None]], 1).reshape(-1),
    )


@pytest.mark.parametrize("ep,epr,m,k", [(2, 4, 13, 3), (4, 8, 37, 4), (8, 16, 0, 8), (8, 16, 128, 8)])
def test_ep_dispatch_fallback(npu, ep, epr, m, k):
    from pithtrain.kernels import ep_dispatch_recv_idx, ep_dispatch_send_idx

    torch.manual_seed(0)
    topk = (
        torch.stack([torch.randperm(ep * epr)[:k] for _ in range(m)]).to(npu)
        if m
        else torch.empty((0, k), dtype=torch.long, device=npu)
    )
    ref = reference_send(topk.cpu(), ep, epr)
    tokens_per, dedup, dispatch, idxs, expand, send_meta = ep_dispatch_send_idx(topk, ep * epr, ep, epr)
    assert torch.equal(tokens_per.cpu(), ref["tokens_per_ep_rank"])
    assert torch.equal(dedup.cpu(), ref["dedup"])
    assert torch.equal(idxs.cpu(), ref["idxs"])
    assert torch.equal(expand.cpu(), ref["expand"])
    assert torch.equal(send_meta.cpu(), ref["send_meta"])
    assert torch.equal(dispatch[: int(ref["dedup"].sum())].cpu(), ref["dispatch"])

    rows = ref["send_meta"].view(ep, epr + 1)
    recv_rows = rows[0].repeat(ep, 1)
    recv_meta = recv_rows.reshape(-1).to(npu)
    recv_expand = expand[: int(ref["tokens_per_ep_rank"][0])].repeat(ep).to(npu)
    expert_idxs, recv_expand_out = ep_dispatch_recv_idx(recv_meta, recv_expand, ep, epr)
    dedup_start = (recv_rows[:, epr].cumsum(0) - recv_rows[:, epr]).to(npu)
    want_expert = torch.arange(epr, device=npu).repeat(ep).repeat_interleave(
        recv_rows[:, :epr].reshape(-1).to(npu)
    )
    want_expand = recv_expand + dedup_start.repeat_interleave(recv_rows[:, :epr].sum(1).to(npu))
    assert torch.equal(expert_idxs, want_expert)
    assert torch.equal(recv_expand_out, want_expand)


@pytest.mark.parametrize("n,g,align", [(0, 4, 128), (17, 4, 8), (300, 4, 128), (65, 8, 16)])
def test_token_scatter_fallback(npu, n, g, align):
    from pithtrain.kernels import scatter_by_expert

    torch.manual_seed(0)
    x = torch.randn(n, 16, device=npu, dtype=torch.bfloat16)
    ids = torch.randint(0, g, (n,), device=npu)
    out, rev, offs, ks, ks_host = scatter_by_expert(x, ids, g, align)
    assert out.shape[0] == int(ks.sum())
    assert torch.equal(offs.cpu(), ks.cumsum(0).to(torch.int32).cpu())
    if n == 0:
        assert ks.numel() == 0 and offs.numel() == 0
        return
    assert torch.equal(out[rev], x)
    start = 0
    for gi in range(g):
        size = int(ks[gi])
        rows = out[start : start + size]
        in_group = (rev >= start) & (rev < start + size)
        assert bool((ids[in_group] == gi).all())
        assert bool((rows[len(ids[in_group]) :] == 0).all())
        start += size
