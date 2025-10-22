import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from nanovllm.utils.context import get_context


def _dist_ready() -> bool:
    return dist.is_available() and dist.is_initialized()


class VocabParallelEmbedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()

        # Safe defaults when dist is not initialized
        if _dist_ready():
            tp_rank = dist.get_rank()
            tp_size = dist.get_world_size()
        else:
            tp_rank = 0
            tp_size = 1

        if tp_size > 1:
            assert num_embeddings % tp_size == 0, "vocab size must be divisible by tensor-parallel size"

        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.num_embeddings = num_embeddings
        self.num_embeddings_per_partition = num_embeddings // tp_size if tp_size > 1 else num_embeddings
        self.vocab_start_idx = self.num_embeddings_per_partition * tp_rank
        self.vocab_end_idx = self.vocab_start_idx + self.num_embeddings_per_partition

        # Local shard (or full table if tp_size == 1)
        self.weight = nn.Parameter(torch.empty(self.num_embeddings_per_partition, embedding_dim))
        # Optional: allow an external loader to shard-copy
        self.weight.weight_loader = self.weight_loader  # harmless if unused

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        """Copy the correct shard from a full embedding matrix into this rank's param."""
        if self.tp_size <= 1:
            param.data.copy_(loaded_weight)  # single-process: copy everything
            return
        shard_size = param.data.size(0)
        start_idx = self.tp_rank * shard_size
        param.data.copy_(loaded_weight.narrow(0, start_idx, shard_size))

    def forward(self, x: torch.Tensor):
        if self.tp_size > 1:
            # Build mask of tokens that belong to this shard
            mask = (x >= self.vocab_start_idx) & (x < self.vocab_end_idx)
            # Shift local indices to shard-local range; others become 0 (masked later)
            x_local = torch.where(mask, x - self.vocab_start_idx, torch.zeros_like(x))
            y = F.embedding(x_local, self.weight)
            # Zero-out embeddings for tokens not in this shard, then sum-reduce across shards
            y = torch.where(mask.unsqueeze(-1), y, torch.zeros_like(y))
            if _dist_ready():
                dist.all_reduce(y)  # sum over shards
            else:
                # If TP>1 was configured but dist not initialized, fail loudly
                raise RuntimeError("Tensor-parallel size > 1 but torch.distributed is not initialized.")
            return y
        else:
            # Single-process: normal embedding
            return F.embedding(x, self.weight)


class ParallelLMHead(VocabParallelEmbedding):
    def __init__(self, num_embeddings: int, embedding_dim: int, bias: bool = False):
        assert not bias, "Bias not supported in ParallelLMHead"
        super().__init__(num_embeddings, embedding_dim)

    def forward(self, x: torch.Tensor):
        context = get_context()
        # For prefill, select the last token of each sequence (packed varlen layout)
        if getattr(context, "is_prefill", False):
            # cu_seqlens_q: [0, l1, l1+l2, ...]; pick index of each sequence's last query token
            last_indices = context.cu_seqlens_q[1:] - 1
            x = x[last_indices].contiguous()

        # Local logits (matmul with local shard of vocab or full vocab if tp_size==1)
        logits_local = F.linear(x, self.weight)  # [B, shard_vocab] or [B, full_vocab]

        if self.tp_size > 1:
            if not _dist_ready():
                raise RuntimeError("Tensor-parallel size > 1 but torch.distributed is not initialized.")

            # Gather shard logits on rank 0 and concat along vocab dimension
            if dist.get_rank() == 0:
                gather_list = [torch.empty_like(logits_local) for _ in range(self.tp_size)]
            else:
                gather_list = None

            dist.gather(logits_local, gather_list=gather_list, dst=0)

            if dist.get_rank() == 0:
                logits = torch.cat(gather_list, dim=-1)  # [B, full_vocab]
            else:
                logits = None  # non-zero ranks return None (caller usually consumes on rank 0)
            return logits

        # Single-process path
        return logits_local