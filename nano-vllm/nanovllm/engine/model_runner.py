import pickle
import torch
import torch.distributed as dist  # kept for type import compatibility only; not used
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory  # not used on CPU path

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:
    """
    CPU-only runner:
      - No NCCL, no process_group, no CUDA graphs.
      - world_size must be 1 (tensor-parallel disabled).
      - All tensors stay on CPU (no pin_memory/cuda(non_blocking) calls).
    """

    def __init__(self, config: Config, rank: int = 0, event: Event | list[Event] | None = None):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = True  # CHANGED: always eager on CPU
        self.world_size = 1        # CHANGED: force single-process / no tensor-parallel
        self.rank = 0
        self.event = None

        # --- CHANGED: No process group / CUDA defaults
        default_dtype = torch.get_default_dtype()
        cfg_dtype = getattr(hf_config, "torch_dtype", None)
        if cfg_dtype is not None:
            torch.set_default_dtype(cfg_dtype)
        # Keep PyTorch default device as CPU

        # Model on CPU
        self.model = Qwen3ForCausalLM(hf_config)
        load_model(self.model, config.model)
        self.sampler = Sampler()

        # Warmup and KV cache allocation (CPU)
        self.warmup_model()
        self.allocate_kv_cache()

        # No CUDA graphs on CPU
        torch.set_default_dtype(default_dtype)

        # No shared memory fanout on CPU path

    # --- CHANGED: no distributed teardown
    def exit(self):
        # Nothing special needed on CPU
        pass

    # --- CHANGED: removed loop/read_shm/write_shm/call fanout (not used on CPU) ---
    # Keeping stubs in case external code calls them; they will no-op or raise.

    def loop(self):
        raise RuntimeError("loop() is disabled in CPU mode (world_size=1).")

    def read_shm(self):
        raise RuntimeError("read_shm() is disabled in CPU mode (no shared memory control).")

    def write_shm(self, method_name, *args):
        raise RuntimeError("write_shm() is disabled in CPU mode (no shared memory control).")

    def call(self, method_name, *args):
        method = getattr(self, method_name, None)
        if method is None:
            raise AttributeError(f"Unknown method: {method_name}")
        return method(*args)

    # --- Warmup on CPU
    def warmup_model(self):
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        num_seqs = min(max_num_batched_tokens // max_model_len, self.config.max_num_seqs)
        if num_seqs <= 0:
            return  # nothing to warm up
        seqs = [Sequence([0] * max_model_len) for _ in range(num_seqs)]
        # tiny warmup to build caches/shapes; avoid heavy compute on CPU
        try:
            self.run(seqs, True)
        except Exception:
            # Warmup is best-effort
            pass

    # --- KV cache allocation on CPU
    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config

        # How many KV blocks to allocate on CPU
        num_kvcache_blocks = int(getattr(config, "num_kvcache_blocks", 128))
        num_kvcache_blocks = max(1, num_kvcache_blocks)

        # SAFETY: derive head_dim if the config doesn’t expose it (e.g., Qwen2Config)
        hidden_size = int(getattr(hf_config, "hidden_size"))
        num_heads = int(getattr(hf_config, "num_attention_heads"))
        head_dim = int(getattr(hf_config, "head_dim", hidden_size // num_heads))

        # KV heads: fall back to num_attention_heads if the field is absent
        num_kv_heads = int(getattr(hf_config, "num_key_value_heads", num_heads))

        # Layers
        num_layers = int(getattr(hf_config, "num_hidden_layers"))

        # DType fallback if config.torch_dtype is None
        dtype = getattr(hf_config, "torch_dtype", None) or torch.get_default_dtype()

        # Allocate CPU KV cache: (2, n_layers, n_blocks, block_size, num_kv_heads, head_dim)
        self.kv_cache = torch.empty(
            2,
            num_layers,
            num_kvcache_blocks,
            self.block_size,
            num_kv_heads,
            head_dim,
            dtype=dtype,
            device="cpu",
        )

        # Wire caches into attention modules (expects per-layer [n_blocks, block_size, num_kv_heads, head_dim])
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

        # Expose the final block count
        config.num_kvcache_blocks = num_kvcache_blocks

    # --- Helpers to prepare inputs (CPU tensors, no pin_memory/cuda transfers)
    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32)  # CPU
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None

        for seq in seqs:
            seqlen = len(seq)
            input_ids.extend(seq[seq.num_cached_tokens:])
            positions.extend(list(range(seq.num_cached_tokens, seqlen)))
            seqlen_q = seqlen - seq.num_cached_tokens
            seqlen_k = seqlen
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue
            for i in range(seq.num_cached_blocks, seq.num_blocks):
                start = seq.block_table[i] * self.block_size
                end = start + (self.block_size if i != seq.num_blocks - 1 else seq.last_block_num_tokens)
                slot_mapping.extend(list(range(start, end)))

        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:  # prefix cache
            block_tables = self.prepare_block_tables(seqs)

        # CPU tensors (no pinned/cuda)
        input_ids = torch.tensor(input_ids, dtype=torch.int64)
        positions = torch.tensor(positions, dtype=torch.int64)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32)

        set_context(
            True,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            slot_mapping,
            None,
            block_tables,
        )
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []

        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1)

        # CPU tensors
        input_ids = torch.tensor(input_ids, dtype=torch.int64)
        positions = torch.tensor(positions, dtype=torch.int64)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32)
        context_lens = torch.tensor(context_lens, dtype=torch.int32)
        block_tables = self.prepare_block_tables(seqs)

        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        return torch.tensor(temperatures, dtype=torch.float32)

    # --- Model run (no CUDA graph branch)
    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        # CPU: always just forward
        hidden = self.model(input_ids, positions)
        return self.model.compute_logits(hidden)

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, is_prefill)
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()
        return token_ids

    # --- CHANGED: CUDA graph capture removed entirely
    @torch.inference_mode()
    def capture_cudagraph(self):
        # No-op on CPU
        return