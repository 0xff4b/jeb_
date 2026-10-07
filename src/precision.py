import torch


def cuda_autocast_dtype(device: torch.device) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def autocast_dtype(device: torch.device) -> torch.dtype | None:
    if device.type == "mps":
        # MPS bfloat16 tensors require macOS Sonoma or newer.
        return (torch.bfloat16 if torch.backends.mps.is_macos_or_newer(14, 0)
                else torch.float16)
    return cuda_autocast_dtype(device)
