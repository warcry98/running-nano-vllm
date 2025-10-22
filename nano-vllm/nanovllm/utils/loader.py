import os
from glob import glob
import torch
from torch import nn
from safetensors import safe_open


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor, *args, **kwargs):
    param.data.copy_(loaded_weight)


def _build_param_map(model: nn.Module) -> dict[str, nn.Parameter]:
    # Fast membership check for named parameters
    return {name: p for name, p in model.named_parameters()}


def _maybe_get_param(model: nn.Module, name: str) -> nn.Parameter | None:
    # Avoid get_parameter() raising; just search the map
    for n, p in model.named_parameters():
        if n == name:
            return p
    return None


def _rewrite_packed_name(weight_name: str, mapping: dict[str, tuple[str, object]], param_names: set[str]):
    """
    Try to rewrite `...<key>...` -> `...<value[0]>...` for packed modules.
    Return (param_name, shard_id) or (None, None) if no valid rewrite.
    Prefer longest keys first to avoid partial collisions.
    """
    for k, (target, shard_id) in sorted(mapping.items(), key=lambda x: -len(x[0])):
        # Prefer precise segment match like ".q_proj." to avoid accidental substring replacements
        token = f".{k}."
        if token in weight_name:
            candidate = weight_name.replace(token, f".{target}.")
            if candidate in param_names:
                return candidate, shard_id
        # Also allow exact end matches like ".q_proj.weight"
        suffix = f".{k}.weight"
        if weight_name.endswith(suffix):
            candidate = weight_name[: -len(suffix)] + f".{target}.weight"
            if candidate in param_names:
                return candidate, shard_id
    return None, None


def load_model(model: nn.Module, path: str, *, strict: bool = False, check_shape: bool = False):
    """
    Robust loader:
      - Skips safetensors keys that don't map to an nn.Parameter.
      - Supports packed module remapping via `model.packed_modules_mapping`.
      - If `check_shape` is True, raises on shape mismatch; otherwise attempts copy (PyTorch will raise if incompatible).
      - If `strict` is True, raises when a key could not be loaded (missing param).
    """
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {}) or {}
    param_map = _build_param_map(model)
    loaded_keys = []
    skipped_keys = []

    for file in glob(os.path.join(path, "*.safetensors")):
        with safe_open(file, framework="pt", device="cpu") as f:
            for weight_name in f.keys():
                tensor = f.get_tensor(weight_name)

                # 1) Try packed rewrite first
                param_name, shard_id = _rewrite_packed_name(weight_name, packed_modules_mapping, set(param_map.keys()))
                if param_name is not None:
                    param = param_map[param_name]
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    if check_shape and tensor.shape != tuple(param.data.shape if shard_id is None else param.data.shape):
                        raise RuntimeError(
                            f"Shape mismatch for {weight_name} -> {param_name}: "
                            f"loaded {tuple(tensor.shape)} vs param {tuple(param.data.shape)}"
                        )
                    weight_loader(param, tensor, shard_id)
                    loaded_keys.append(weight_name)
                    continue

                # 2) No packed rewrite; try exact parameter name
                if weight_name in param_map:
                    param = param_map[weight_name]
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    if check_shape and tensor.shape != tuple(param.data.shape):
                        raise RuntimeError(
                            f"Shape mismatch for {weight_name}: loaded {tuple(tensor.shape)} vs param {tuple(param.data.shape)}"
                        )
                    weight_loader(param, tensor)
                    loaded_keys.append(weight_name)
                    continue

                # 3) Key doesn’t correspond to a parameter (could be buffer or pruned bias) -> skip
                skipped_keys.append(weight_name)

    if strict and skipped_keys:
        missing = ", ".join(skipped_keys[:10]) + ("..." if len(skipped_keys) > 10 else "")
        raise KeyError(f"Some weights were not loaded into parameters (first 10 shown): {missing}")

    # Optional: print a tiny summary (comment out if you don't want stdout noise)
    # print(f"[loader] loaded={len(loaded_keys)} skipped={len(skipped_keys)}")