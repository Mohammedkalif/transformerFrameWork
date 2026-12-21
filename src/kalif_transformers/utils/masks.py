import torch
from torch import Tensor


def padding_mask(input_ids: Tensor, pad_token_id: int) -> Tensor:
    return input_ids.ne(pad_token_id)


def causal_mask(query_len: int, key_len: int, *, offset: int = 0, device=None) -> Tensor:
    q = torch.arange(offset, offset + query_len, device=device)
    k = torch.arange(key_len, device=device)
    return k[None, :] <= q[:, None]


def normalize_mask(
    mask: Tensor, *, batch: int, query_len: int, key_len: int, heads: int | None = None
) -> Tensor:
    if mask.dtype != torch.bool and not mask.is_floating_point():
        raise TypeError("attention mask must be bool (True = allowed) or floating additive")
    if mask.ndim == 2:
        mask = mask[None, None, :, :]
    elif mask.ndim == 3:
        mask = mask[:, None, :, :]
    elif mask.ndim != 4:
        raise ValueError("attention mask must be [Q,K], [B,Q,K], or [B,H,Q,K]")
    if (
        mask.shape[0] not in (1, batch)
        or mask.shape[-2] not in (1, query_len)
        or mask.shape[-1] != key_len
    ):
        raise ValueError(
            f"mask shape {tuple(mask.shape)} incompatible with B={batch}, Q={query_len}, K={key_len}"
        )
    if heads is not None and mask.shape[1] not in (1, heads):
        raise ValueError("mask head dimension must be 1 or n_heads")
    return mask


def combine_masks(
    attention_mask: Tensor | None,
    key_padding_mask: Tensor | None,
    *,
    batch: int,
    query_len: int,
    key_len: int,
    device,
) -> Tensor | None:
    result = (
        None
        if attention_mask is None
        else normalize_mask(
            attention_mask.to(device), batch=batch, query_len=query_len, key_len=key_len
        )
    )
    if key_padding_mask is None:
        return result
    if key_padding_mask.shape != (batch, key_len) or key_padding_mask.dtype != torch.bool:
        raise ValueError(f"padding mask must be bool [B,K] = {(batch, key_len)}")
    key_mask = key_padding_mask.to(device)[:, None, None, :]
    if result is None:
        return key_mask
    return (
        result & key_mask
        if result.dtype == torch.bool
        else result.masked_fill(~key_mask, float("-inf"))
    )
