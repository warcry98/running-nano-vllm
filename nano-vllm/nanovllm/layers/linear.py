import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist


# ---------- helpers ----------
def _dist_ready() -> bool:
    return dist.is_available() and dist.is_initialized()

def _tp_info() -> tuple[int, int]:
    if _dist_ready():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1

def _safe_divide(numerator: int, denominator: int) -> int:
    # Only enforce divisibility when TP is actually enabled
    if denominator > 1:
        assert numerator % denominator == 0, f"{numerator=} not divisible by {denominator=}"
        return numerator // denominator
    return numerator
# -----------------------------


class LinearBase(nn.Module):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        tp_dim: int | None = None,  # 0 for column-parallel, 1 for row-parallel
    ):
        super().__init__()
        self.tp_dim = tp_dim
        self.tp_rank, self.tp_size = _tp_info()

        # Weight is already sized for the local shard (or full if tp_size==1)
        self.weight = nn.Parameter(torch.empty(output_size, input_size))
        self.weight.weight_loader = self.weight_loader  # set by subclasses

        if bias:
            self.bias = nn.Parameter(torch.empty(output_size))
            self.bias.weight_loader = self.weight_loader
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class ReplicatedLinear(LinearBase):
    def __init__(self, input_size: int, output_size: int, bias: bool = False):
        super().__init__(input_size, output_size, bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, *args, **kwargs):
        # Copy the whole tensor (replicated)
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class ColumnParallelLinear(LinearBase):
    def __init__(self, input_size: int, output_size: int, bias: bool = False):
        # Split output dimension across TP ranks
        _, tp_size = _tp_info()
        local_out = _safe_divide(output_size, tp_size)
        super().__init__(input_size, local_out, bias, tp_dim=0)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, *args, **kwargs):
        """
        loaded_weight shape: [output_size, input_size] for the FULL matrix.
        Copy only this rank's row slice when tp_size>1, else copy all.
        """
        if self.tp_size <= 1:
            param.data.copy_(loaded_weight)
            return
        shard_size = param.data.size(self.tp_dim)                 # rows owned by this rank
        start_idx = self.tp_rank * shard_size
        param.data.copy_(loaded_weight.narrow(self.tp_dim, start_idx, shard_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class MergedColumnParallelLinear(ColumnParallelLinear):
    def __init__(self, input_size: int, output_sizes: list[int], bias: bool = False):
        self.output_sizes = output_sizes[:]  # full (pre-shard) sizes for each merged head
        super().__init__(input_size, sum(output_sizes), bias)

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: int,
        *args, **kwargs
    ):
        """
        loaded_weight is the FULL tensor for the specific sub-projection (e.g., gate or up),
        shape = [output_sizes[loaded_shard_id], input_size].

        We must write it into the correct row slice of the concatenated param:
          rows [ sum(prev output_sizes) : sum(prev)+output_sizes[loaded_shard_id] )
        When TP>1, we further take this rank's chunk of rows.
        """
        # Compute destination slice (rows) for this sub-projection in the concatenated matrix
        shard_global_rows = self.output_sizes[loaded_shard_id]
        shard_offset_rows = sum(self.output_sizes[:loaded_shard_id])

        # Local view (handles both TP==1 and TP>1; we'll divide by tp_size below)
        local_rows = shard_global_rows if self.tp_size == 1 else shard_global_rows // self.tp_size
        local_offset = shard_offset_rows if self.tp_size == 1 else shard_offset_rows // self.tp_size

        dst_view = param.data.narrow(self.tp_dim, local_offset, local_rows)

        # Source: either full shard (TP==1) or this rank's row-chunk (TP>1)
        if self.tp_size > 1:
            src_chunk = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        else:
            src_chunk = loaded_weight

        # Final copy into the correct slice
        dst_view.copy_(src_chunk)

class QKVParallelLinear(ColumnParallelLinear):
    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int | None = None,
        bias: bool = False,
    ):
        _, tp_size = _tp_info()
        total_num_kv_heads = total_num_kv_heads or total_num_heads

        self.head_size = head_size
        self.num_heads = _safe_divide(total_num_heads, tp_size)
        self.num_kv_heads = _safe_divide(total_num_kv_heads, tp_size)

        total_out = (total_num_heads + 2 * total_num_kv_heads) * head_size  # FULL rows
        super().__init__(hidden_size, total_out, bias)  # ColumnParallel will size locally

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: str, *args, **kwargs):
        """
        loaded_weight is the FULL tensor for a single component shard: 'q', 'k', or 'v'
        with shape [rows_for_that_component, hidden_size].
        Copy only this rank's portion into the correct slice of the local param.
        """
        assert loaded_shard_id in ("q", "k", "v")

        if self.tp_size <= 1:
            # In single-process, param already has (q|k|v) rows concatenated across calls,
            # so just write into the correct slice.
            if loaded_shard_id == "q":
                shard_size = self.num_heads * self.head_size
                shard_offset = 0
            elif loaded_shard_id == "k":
                shard_size = self.num_kv_heads * self.head_size
                shard_offset = self.num_heads * self.head_size
            else:  # 'v'
                shard_size = self.num_kv_heads * self.head_size
                shard_offset = self.num_heads * self.head_size + self.num_kv_heads * self.head_size

            dst_view = param.data.narrow(self.tp_dim, shard_offset, shard_size)
            dst_view.copy_(loaded_weight)
            return

        # TP>1: same logic, but take this rank's chunk from the full component and copy into local slice
        if loaded_shard_id == "q":
            shard_size = self.num_heads * self.head_size
            shard_offset = 0
        elif loaded_shard_id == "k":
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size
        else:  # 'v'
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size + self.num_kv_heads * self.head_size

        dst_view = param.data.narrow(self.tp_dim, shard_offset, shard_size)
        src_chunk = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        dst_view.copy_(src_chunk)


class RowParallelLinear(LinearBase):
    def __init__(self, input_size: int, output_size: int, bias: bool = False):
        # Split input dimension across TP ranks (each rank holds a slice of columns)
        _, tp_size = _tp_info()
        local_in = _safe_divide(input_size, tp_size)
        super().__init__(local_in, output_size, bias, tp_dim=1)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, *args, **kwargs):
        """
        loaded_weight shape: [output_size, input_size] for the FULL matrix.
        Copy only this rank's column slice when tp_size>1, else copy all.
        """
        if self.tp_size <= 1:
            param.data.copy_(loaded_weight)
            return
        shard_size = param.data.size(self.tp_dim)  # input cols owned by this rank
        start_idx = self.tp_rank * shard_size
        param.data.copy_(loaded_weight.narrow(self.tp_dim, start_idx, shard_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Local matmul on this rank's input slice and weight slice
        # Bias is applied only once (rank 0) then summed across ranks.
        y = F.linear(x, self.weight, self.bias if (self.tp_size == 1 or self.tp_rank == 0) else None)

        if self.tp_size > 1:
            if not _dist_ready():
                raise RuntimeError("RowParallelLinear requires torch.distributed initialized when tp_size>1.")
            dist.all_reduce(y)  # sum partial outputs from all ranks

        return y