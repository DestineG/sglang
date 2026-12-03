"""Unit tests for Per-Row INT8 and Split-Half Per-Row INT4 GDN state quantization."""

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.fla.fused_recurrent import (
    fused_recurrent_gated_delta_rule_packed_decode,
    fused_recurrent_gdn_int4_packed_decode,
    fused_recurrent_gdn_int8_packed_decode,
)
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.configs.mamba_utils import (
    Mamba2CacheParams,
    Mamba2StateDType,
    Mamba2StateShape,
)


def _quantize_int8(h_f32: torch.Tensor):
    row_max = h_f32.abs().amax(dim=-1).clamp_min(1e-12)
    h_scale = (row_max / 127.0).to(torch.bfloat16)
    inv_s = 1.0 / h_scale.float().unsqueeze(-1)
    h_q = (h_f32 * inv_s).round().clamp(-127.0, 127.0).to(torch.int8)
    return h_q, h_scale


def _dequantize_int8(h_q: torch.Tensor, h_scale: torch.Tensor):
    return h_q.float() * h_scale.float().unsqueeze(-1)


def _quantize_int4(h_f32: torch.Tensor):
    row_max = h_f32.abs().amax(dim=-1).clamp_min(1e-12)
    h_scale = (row_max / 7.0).to(torch.bfloat16)
    inv_s = 1.0 / h_scale.float().unsqueeze(-1)
    half = h_f32.shape[-1] // 2
    lo = ((h_f32[..., :half] * inv_s).round().clamp(-7.0, 7.0).to(torch.int16) + 8).to(
        torch.uint8
    )
    hi = ((h_f32[..., half:] * inv_s).round().clamp(-7.0, 7.0).to(torch.int16) + 8).to(
        torch.uint8
    )
    return (lo | (hi << 4)), h_scale


def _dequantize_int4(h_q: torch.Tensor, h_scale: torch.Tensor):
    lo = ((h_q & 0x0F).to(torch.int16) - 8).float()
    hi = (((h_q >> 4) & 0x0F).to(torch.int16) - 8).float()
    return torch.cat([lo, hi], dim=-1) * h_scale.float().unsqueeze(-1)


def _sqnr_db(ref: torch.Tensor, test: torch.Tensor) -> float:
    sig = ref.float().pow(2).sum().item()
    noise = (ref.float() - test.float()).pow(2).sum().item()
    if noise == 0.0:
        return 100.0
    return float(10.0 * torch.log10(torch.tensor(sig / max(noise, 1e-30))).item())


def _make_inputs(B: int, H: int, HV: int, K: int, V: int, seed: int = 42):
    g = torch.Generator(device="cuda").manual_seed(seed)
    qkv_dim = H * K + H * K + HV * V
    mixed_qkv = torch.randn(B, qkv_dim, device="cuda", dtype=torch.bfloat16, generator=g) * 0.5
    a = torch.randn(B, HV, device="cuda", dtype=torch.bfloat16, generator=g) * 0.3
    b = torch.randn(B, HV, device="cuda", dtype=torch.bfloat16, generator=g) * 0.3
    A_log = torch.randn(HV, device="cuda", dtype=torch.float32, generator=g) * 0.2 - 1.0
    dt_bias = torch.randn(HV, device="cuda", dtype=torch.bfloat16, generator=g) * 0.2
    return mixed_qkv, a, b, A_log, dt_bias


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["int8", "int4"])
@pytest.mark.parametrize("H,HV", [(16, 16), (16, 32)])
def test_gdn_state_quant_multistep_accuracy(mode: str, H: int, HV: int):
    B, K, V, num_slots, steps = 8, 128, 128, 16, 16
    scale = K**-0.5

    # Realistic non-uniform per-row scale (100x+ dynamic range across V rows)
    gen = torch.Generator(device="cuda").manual_seed(123)
    row_scales = torch.exp(torch.linspace(-2.5, 2.5, V, device="cuda")).view(1, 1, V, 1)
    h_init = torch.randn(num_slots, HV, V, K, device="cuda", dtype=torch.float32, generator=gen) * row_scales

    h_ref = h_init.clone()
    if mode == "int8":
        h_q, h_scale = _quantize_int8(h_init)
    else:
        h_q, h_scale = _quantize_int4(h_init)

    indices = torch.tensor([0, 2, 4, 5, 7, 9, 11, 13], device="cuda", dtype=torch.int64)
    out_ref = torch.empty(B, 1, HV, V, device="cuda", dtype=torch.bfloat16)
    out_q = torch.empty(B, 1, HV, V, device="cuda", dtype=torch.bfloat16)

    for step in range(steps):
        mixed_qkv, a, b, A_log, dt_bias = _make_inputs(B, H, HV, K, V, seed=100 + step)
        fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=h_ref,
            out=out_ref,
            ssm_state_indices=indices,
            use_qk_l2norm_in_kernel=True,
        )
        if mode == "int8":
            fused_recurrent_gdn_int8_packed_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=scale,
                h_q=h_q,
                h_scale=h_scale,
                out=out_q,
                ssm_state_indices=indices,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            fused_recurrent_gdn_int4_packed_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=scale,
                h_q=h_q,
                h_scale=h_scale,
                out=out_q,
                ssm_state_indices=indices,
                use_qk_l2norm_in_kernel=True,
            )

    assert torch.isfinite(out_q).all()
    assert torch.isfinite(h_scale).all()
    out_sqnr = _sqnr_db(out_ref, out_q)
    cos = F.cosine_similarity(out_ref.float().flatten(), out_q.float().flatten(), dim=0).item()

    h_deq = _dequantize_int8(h_q, h_scale) if mode == "int8" else _dequantize_int4(h_q, h_scale)
    state_sqnr = _sqnr_db(h_ref[indices], h_deq[indices])

    if mode == "int8":
        assert out_sqnr > 30.0, f"INT8 16-step output SQNR too low: {out_sqnr:.2f} dB"
        assert state_sqnr > 30.0, f"INT8 16-step state SQNR too low: {state_sqnr:.2f} dB"
        assert cos > 0.999, f"INT8 16-step cosine too low: {cos:.6f}"
    else:
        assert out_sqnr > 11.0, f"INT4 16-step output SQNR too low: {out_sqnr:.2f} dB"
        assert state_sqnr > 11.0, f"INT4 16-step state SQNR too low: {state_sqnr:.2f} dB"
        assert cos > 0.96, f"INT4 16-step cosine too low: {cos:.6f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["int8", "int4"])
def test_gdn_state_quant_padding_slot_and_cold_slot(mode: str):
    B, H, HV, K, V, num_slots = 4, 16, 16, 128, 128, 8
    scale = K**-0.5
    mixed_qkv, a, b, A_log, dt_bias = _make_inputs(B, H, HV, K, V, seed=7)

    # Slot 0 is cold (all zeros), slot 1 has active state, slots 2 and 3 are padding (-1)
    h_init = torch.zeros(num_slots, HV, V, K, device="cuda", dtype=torch.float32)
    h_init[1] = torch.randn(HV, V, K, device="cuda", dtype=torch.float32) * 0.2
    if mode == "int8":
        h_q, h_scale = _quantize_int8(h_init)
    else:
        h_q, h_scale = _quantize_int4(h_init)
    h_q[0].zero_()
    h_scale[0].zero_()

    sentinel_q = h_q[5].clone()
    sentinel_s = h_scale[5].clone()

    indices = torch.tensor([0, 1, -1, -1], device="cuda", dtype=torch.int64)
    out = torch.full((B, 1, HV, V), 123.0, device="cuda", dtype=torch.bfloat16)

    fn = (
        fused_recurrent_gdn_int8_packed_decode
        if mode == "int8"
        else fused_recurrent_gdn_int4_packed_decode
    )
    fn(
        mixed_qkv=mixed_qkv,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        h_q=h_q,
        h_scale=h_scale,
        out=out,
        ssm_state_indices=indices,
        use_qk_l2norm_in_kernel=True,
    )

    assert torch.isfinite(out[:2]).all()
    assert torch.isfinite(h_scale[0]).all()
    assert torch.isfinite(h_scale[1]).all()
    assert torch.equal(h_q[5], sentinel_q)
    assert torch.equal(h_scale[5], sentinel_s)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["int8", "int4"])
def test_gdn_state_quant_cuda_graph_replay(mode: str):
    B, H, HV, K, V, num_slots = 4, 16, 32, 128, 128, 8
    scale = K**-0.5
    mixed_qkv, a, b, A_log, dt_bias = _make_inputs(B, H, HV, K, V, seed=99)
    h_init = torch.randn(num_slots, HV, V, K, device="cuda", dtype=torch.float32) * 0.1

    if mode == "int8":
        h_q_eager, h_s_eager = _quantize_int8(h_init)
        fn = fused_recurrent_gdn_int8_packed_decode
    else:
        h_q_eager, h_s_eager = _quantize_int4(h_init)
        fn = fused_recurrent_gdn_int4_packed_decode

    h_q_graph = h_q_eager.clone()
    h_s_graph = h_s_eager.clone()
    indices = torch.tensor([0, 1, 2, 3], device="cuda", dtype=torch.int64)
    out_eager = torch.empty(B, 1, HV, V, device="cuda", dtype=torch.bfloat16)
    out_graph = torch.empty(B, 1, HV, V, device="cuda", dtype=torch.bfloat16)

    # Warmup on separate copy so Triton compiles before capture
    h_q_warm, h_s_warm = h_q_eager.clone(), h_s_eager.clone()
    fn(
        mixed_qkv=mixed_qkv,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        h_q=h_q_warm,
        h_scale=h_s_warm,
        out=out_eager,
        ssm_state_indices=indices,
        use_qk_l2norm_in_kernel=True,
    )
    torch.cuda.synchronize()

    for _ in range(2):
        fn(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            h_q=h_q_eager,
            h_scale=h_s_eager,
            out=out_eager,
            ssm_state_indices=indices,
            use_qk_l2norm_in_kernel=True,
        )

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            h_q=h_q_graph,
            h_scale=h_s_graph,
            out=out_graph,
            ssm_state_indices=indices,
            use_qk_l2norm_in_kernel=True,
        )
    g.replay()
    g.replay()
    torch.cuda.synchronize()

    assert torch.equal(out_eager, out_graph)
    assert torch.equal(h_q_eager, h_q_graph)
    assert torch.equal(h_s_eager, h_s_graph)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["off", "int8", "int4"])
def test_mamba_pool_quant_clear_and_copy(mode: str, monkeypatch):
    if mode == "off":
        monkeypatch.delenv("SGLANG_GDN_STATE_QUANT", raising=False)
    else:
        monkeypatch.setenv("SGLANG_GDN_STATE_QUANT", mode)

    shape = Mamba2StateShape.create(
        tp_world_size=1,
        intermediate_size=2048,
        n_groups=1,
        num_heads=16,
        head_dim=128,
        state_size=128,
        conv_kernel=4,
    )
    cache_params = Mamba2CacheParams(
        shape=shape,
        dtype=Mamba2StateDType(conv=torch.bfloat16, temporal=torch.float32),
        layers=[0, 1],
    )
    pool = MambaPool(
        size=8,
        spec_state_size=0,
        cache_params=cache_params,
        mamba_layer_ids=[0, 1],
        device="cuda",
    )

    if mode == "off":
        assert pool.mamba_cache.temporal.dtype == torch.float32
        assert pool.mamba_cache.temporal_scale is None
        return

    assert pool.mamba_cache.temporal_scale is not None
    assert pool.mamba_cache.temporal_scale.dtype == torch.bfloat16
    assert pool.mamba_cache.temporal_scale.shape == (2, 9, 16, 128)
    if mode == "int8":
        assert pool.mamba_cache.temporal.dtype == torch.int8
        assert pool.mamba_cache.temporal.shape == (2, 9, 16, 128, 128)
    else:
        assert pool.mamba_cache.temporal.dtype == torch.uint8
        assert pool.mamba_cache.temporal.shape == (2, 9, 16, 128, 64)

    pool.mamba_cache.temporal[:, 2].fill_(7)
    pool.mamba_cache.temporal_scale[:, 2].fill_(0.25)
    pool.mamba_cache.temporal_scale[:, 3].fill_(float("nan"))

    pool.clear_slots(torch.tensor([3], device="cuda", dtype=torch.int64))
    assert torch.isfinite(pool.mamba_cache.temporal_scale[:, 3]).all()
    assert (pool.mamba_cache.temporal_scale[:, 3] == 0).all()

    pool.copy_from(
        torch.tensor([2], device="cuda", dtype=torch.int64),
        torch.tensor([5], device="cuda", dtype=torch.int64),
    )
    assert torch.equal(pool.mamba_cache.temporal[:, 5], pool.mamba_cache.temporal[:, 2])
    assert torch.equal(
        pool.mamba_cache.temporal_scale[:, 5], pool.mamba_cache.temporal_scale[:, 2]
    )

    layer0 = pool.mamba_cache.at_layer_idx(0)
    assert layer0.temporal_scale is not None
    assert layer0.temporal_scale.shape == (9, 16, 128)


def test_mamba_cache_per_req_quant_sizing(monkeypatch):
    shape = Mamba2StateShape.create(
        tp_world_size=1,
        intermediate_size=2048,
        n_groups=1,
        num_heads=16,
        head_dim=128,
        state_size=128,
        conv_kernel=4,
    )
    params = Mamba2CacheParams(
        shape=shape,
        dtype=Mamba2StateDType(conv=torch.bfloat16, temporal=torch.float32),
        layers=list(range(24)),
    )

    monkeypatch.delenv("SGLANG_GDN_STATE_QUANT", raising=False)
    fp32_bytes = params.mamba_cache_per_req

    monkeypatch.setenv("SGLANG_GDN_STATE_QUANT", "int8")
    int8_bytes = params.mamba_cache_per_req

    monkeypatch.setenv("SGLANG_GDN_STATE_QUANT", "int4")
    int4_bytes = params.mamba_cache_per_req

    # Verify exact bytes: conv + (ssm_q + bf16_scale) across 24 layers
    conv_bytes = sum(int(s[0] * s[1]) for s in shape.conv) * 2
    hv, v_dim, k_dim = shape.temporal
    assert int8_bytes == (conv_bytes + hv * v_dim * k_dim + hv * v_dim * 2) * 24
    assert int4_bytes == (conv_bytes + hv * v_dim * (k_dim // 2) + hv * v_dim * 2) * 24
    assert fp32_bytes / int8_bytes > 3.5
    assert fp32_bytes / int4_bytes > 6.5
