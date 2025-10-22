import torch
from torch import nn
from nanovllm.utils.context import get_context

# -------------------------
# Utilities (no Triton, no flash_attn)
# -------------------------

def _segments_from_cu(cu: torch.Tensor):
    # cu: [0, L1, L1+L2, ...] (int32/int64, on CPU is fine)
    return (cu[1:] - cu[:-1]).tolist()

def _pack_flat(x: torch.Tensor) -> torch.Tensor:
    # x: (N, num_heads, head_dim) -> (N, D) where D = H*Dh
    return x.reshape(x.shape[0], -1).contiguous()

def _masked_softmax(logits: torch.Tensor, mask: torch.Tensor):
    # logits: (Tq, Tk), mask: (Tq, Tk) with True for valid positions
    logits = logits.masked_fill(~mask, float("-inf"))
    return torch.softmax(logits, dim=-1)

def _causal_mask(Tq: int, Tk: int, device):
    # [Tq, Tk] True if j <= i (causal)
    i = torch.arange(Tq, device=device)[:, None]
    j = torch.arange(Tk, device=device)[None, :]
    return j <= i

def _batched_varlen_attention(q, k, v, cu_q, cu_k, max_seqlen_q, max_seqlen_k, scale, causal=True):
    """
    q: (Nq, Hq, Dh), k/v: (Nk, Hk, Dh) where Hq may be a multiple of Hk.
    """
    device = q.device
    Hq, Dh = q.shape[1], q.shape[2]
    Hk = k.shape[1]
    assert Dh == k.shape[2] == v.shape[2], "head_dim mismatch"
    assert Hq % Hk == 0, f"Hq({Hq}) must be a multiple of Hk({Hk})"
    group = Hq // Hk  # number of query heads per KV head

    B = cu_q.numel() - 1
    q_lens = _segments_from_cu(cu_q)
    k_lens = _segments_from_cu(cu_k)

    out = torch.empty_like(q)

    q_start = 0
    k_start = 0
    for b in range(B):
        Lq = q_lens[b]
        Lk = k_lens[b]
        q_b = q[q_start:q_start+Lq]        # (Lq, Hq, Dh)
        k_b = k[k_start:k_start+Lk]        # (Lk, Hk, Dh)
        v_b = v[k_start:k_start+Lk]        # (Lk, Hk, Dh)

        o_b = torch.empty_like(q_b)
        mask = _causal_mask(Lq, Lk, device) if causal else torch.ones((Lq, Lk), dtype=torch.bool, device=device)

        for h in range(Hq):
            hk = h // group                 # map query head -> kv head
            qh = q_b[:, h, :]               # (Lq, Dh)
            kh = k_b[:, hk, :].transpose(0, 1)  # (Dh, Lk)
            vh = v_b[:, hk, :]              # (Lk, Dh)

            scores = (qh @ kh) * scale      # (Lq, Lk)
            prob = _masked_softmax(scores, mask)
            o_b[:, h, :] = prob @ vh        # (Lq, Dh)

        out[q_start:q_start+Lq] = o_b
        q_start += Lq
        k_start += Lk

    return out

def _decode_attention_with_cache(q, k_cache, v_cache, context_lens, scale, causal=True):
    """
    q: (B, Hq, Dh)
    k_cache/v_cache: (T, Hk, Dh) or (T, Hk*Dh) or (nb, bs, Hk, Dh), where Hq may be multiple of Hk.
    """
    if k_cache.numel() == 0 or v_cache.numel() == 0:
        return q

    B, Hq, Dh = q.shape

    def _as_THD(t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 2:
            T = t.shape[0]
            Hk = t.shape[1] // Dh
            return t.view(T, Hk, Dh)
        if t.dim() == 3:
            return t
        if t.dim() == 4:
            nb, bs, Hk, dh = t.shape
            assert dh == Dh, f"Dh mismatch: cache Dh={dh} vs q Dh={Dh}"
            return t.reshape(nb * bs, Hk, Dh)
        raise AssertionError(f"Unsupported cache ndim={t.dim()}")

    k_cache = _as_THD(k_cache)
    v_cache = _as_THD(v_cache)
    Hk = k_cache.shape[1]
    assert Hq % Hk == 0, f"Hq({Hq}) must be a multiple of Hk({Hk})"
    group = Hq // Hk

    T_total = int(context_lens.sum().item())
    if T_total > k_cache.shape[0]:
        raise ValueError(f"Requested {T_total} cached tokens, but cache has {k_cache.shape[0]}.")

    k_used = k_cache[:T_total]  # (T_total, Hk, Dh)
    v_used = v_cache[:T_total]

    offsets = torch.nn.functional.pad(context_lens.cumsum(0), (1, 0))
    out = torch.empty_like(q)
    device = q.device

    for b in range(B):
        Lk = int(context_lens[b].item())
        if Lk == 0:
            out[b] = q[b]
            continue
        start, end = int(offsets[b].item()), int(offsets[b+1].item())
        k_b = k_used[start:end]  # (Lk, Hk, Dh)
        v_b = v_used[start:end]

        o_b = torch.empty((Hq, Dh), device=device, dtype=q.dtype)
        for h in range(Hq):
            hk = h // group
            qh = q[b, h:h+1, :]                  # (1, Dh)
            kh = k_b[:, hk, :].transpose(0, 1)    # (Dh, Lk)
            vh = v_b[:, hk, :]                    # (Lk, Dh)
            scores = (qh @ kh) * scale
            prob = torch.softmax(scores, dim=-1)
            o_b[h, :] = (prob @ vh).squeeze(0)
        out[b] = o_b

    return out

# -------------------------
# KV cache (no Triton)
# -------------------------

def store_kvcache(key: torch.Tensor, value: torch.Tensor,
                  k_cache: torch.Tensor, v_cache: torch.Tensor,
                  slot_mapping: torch.Tensor):
    """
    key/value: (N, H, Dh)  (H = num_kv_heads)
    cache can be:
      - (num_slots, H*Dh)
      - (num_slots, H, Dh)
      - (num_blocks, block_size, H, Dh)   <-- supported now
    slot_mapping: (N,) absolute slot indices (0..num_blocks*block_size-1) or -1 to skip
    """
    assert slot_mapping.numel() == key.shape[0]
    N, H, Dh = key.shape
    D = H * Dh

    # Normalize cache views to (num_slots, H*Dh)
    def _as_2d(t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 2:
            return t
        if t.dim() == 3:
            # (num_slots, H, Dh) -> (num_slots, H*Dh)
            assert t.shape[1:] == (H, Dh), f"3D cache shape mismatch: {t.shape} vs (H={H},Dh={Dh})"
            return t.reshape(t.shape[0], -1)
        if t.dim() == 4:
            # (num_blocks, block_size, H, Dh) -> (num_slots, H*Dh)
            assert t.shape[-2:] == (H, Dh), f"4D cache shape mismatch: {t.shape} vs (*,*,H={H},Dh={Dh})"
            return t.reshape(t.shape[0] * t.shape[1], -1)
        raise AssertionError(f"Unsupported cache ndim={t.dim()}")

    k_cache_view = _as_2d(k_cache)
    v_cache_view = _as_2d(v_cache)
    assert k_cache_view.shape[1] == D and v_cache_view.shape[1] == D

    kv_flat = _pack_flat(key)   # (N, D)
    vv_flat = _pack_flat(value) # (N, D)

    slots = slot_mapping.to(torch.long)
    valid = slots != -1
    if valid.any():
        # (optional) guard against OOB slots
        max_slot = k_cache_view.shape[0]
        if torch.any((slots[valid] < 0) | (slots[valid] >= max_slot)):
            raise IndexError(f"slot_mapping has out-of-range indices (max {max_slot-1})")
        k_cache_view.index_copy_(0, slots[valid], kv_flat[valid])
        v_cache_view.index_copy_(0, slots[valid], vv_flat[valid])


# -------------------------
# Attention module (CPU fallback)
# -------------------------

class Attention(nn.Module):
    def __init__(self, num_heads, head_dim, scale, num_kv_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        """
        q, k, v are expected as packed varlen during prefill: (N, H, Dh)
        and as (B, H, Dh) during decode.
        """
        context = get_context()

        # Ensure we're on CPU-friendly tensors
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()

        k_cache, v_cache = self.k_cache, self.v_cache
        if k_cache.numel() and v_cache.numel():
            # Update cache using slot_mapping when provided (safe no-op if slots = -1)
            if hasattr(context, "slot_mapping") and context.slot_mapping is not None:
                store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)

        if context.is_prefill:
            # varlen prefill path (uses cu_seqlens_* and max_seqlen_*)
            # If block_tables/prefix cache requested, switch to caches
            if getattr(context, "block_tables", None) is not None:
                # Prefix already in cache; use them as K/V for attention
                # Expect caches shaped either (T_total, H, Dh) or (T_total, H*Dh)
                k_eff = k_cache if k_cache.numel() else k
                v_eff = v_cache if v_cache.numel() else v
            else:
                k_eff, v_eff = k, v

            o = _batched_varlen_attention(
                q=q,
                k=k_eff,
                v=v_eff,
                cu_q=context.cu_seqlens_q,
                cu_k=context.cu_seqlens_k,
                max_seqlen_q=context.max_seqlen_q,
                max_seqlen_k=context.max_seqlen_k,
                scale=self.scale,
                causal=True,
            )
            return o
        else:
            # Decode path: q expected (B, H, Dh)
            # Attend only to cache (context_lens tells how many tokens per batch)
            return _decode_attention_with_cache(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                context_lens=context.context_lens,
                scale=self.scale,
                causal=True,
            )