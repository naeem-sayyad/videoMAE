"""
Hardware Auto-Detection Module

Detects Intel/Apple/NVIDIA hardware and configures optimal backends
for both VideoMAE (PyTorch) and YOLO (Ultralytics) inference.
"""

import platform
import subprocess
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class HardwareConfig:
    """Hardware configuration determined at runtime."""
    device: str = "cpu"                    # cuda, mps, cpu
    backend: str = "pytorch"               # pytorch, openvino, coreml
    precision: str = "fp32"                # fp32, fp16
    gpu_name: Optional[str] = None
    gpu_memory_mb: Optional[int] = None
    is_apple_silicon: bool = False
    is_intel: bool = False
    is_nvidia: bool = False
    openvino_available: bool = False
    coreml_available: bool = False
    num_workers: int = 4
    platform_name: str = ""

    def summary(self) -> str:
        """Return a human-readable summary of detected hardware."""
        lines = [
            f"Platform:           {self.platform_name}",
            f"Device:             {self.device}",
            f"Backend:            {self.backend}",
            f"Precision:          {self.precision}",
            f"GPU:                {self.gpu_name or 'N/A'}",
            f"GPU Memory:         {f'{self.gpu_memory_mb} MB' if self.gpu_memory_mb else 'N/A'}",
            f"Apple Silicon:      {self.is_apple_silicon}",
            f"Intel:              {self.is_intel}",
            f"NVIDIA:             {self.is_nvidia}",
            f"OpenVINO Available: {self.openvino_available}",
            f"CoreML Available:   {self.coreml_available}",
            f"DataLoader Workers: {self.num_workers}",
        ]
        return "\n".join(lines)


def _check_cuda() -> tuple[bool, Optional[str], Optional[int]]:
    """Check for CUDA GPU availability."""
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            mem = torch.cuda.get_device_properties(0).total_mem // (1024 * 1024)
            return True, name, mem
    except ImportError:
        pass
    return False, None, None


def _check_mps() -> bool:
    """Check for Apple Metal Performance Shaders (MPS) availability."""
    try:
        import torch
        return (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
            and torch.backends.mps.is_built()
        )
    except (ImportError, AttributeError):
        return False


def _check_openvino() -> bool:
    """Check if OpenVINO runtime is installed."""
    try:
        import openvino  # noqa: F401
        return True
    except ImportError:
        return False


def _check_coreml() -> bool:
    """Check if CoreML tools are installed (macOS only)."""
    try:
        import coremltools  # noqa: F401
        return True
    except ImportError:
        return False


def _is_apple_silicon() -> bool:
    """Check if running on Apple Silicon (M1/M2/M3/...)."""
    if platform.system() != "Darwin":
        return False
    try:
        result = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True, text=True, timeout=5
        )
        return "Apple" in result.stdout
    except Exception:
        # Fallback: check architecture
        return platform.machine() == "arm64"


def _is_intel_cpu() -> bool:
    """Check if running on Intel CPU."""
    try:
        if platform.system() == "Darwin":
            result = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, timeout=5
            )
            return "Intel" in result.stdout
        else:
            # Linux/Windows
            cpu_info = platform.processor()
            return "Intel" in cpu_info or "intel" in cpu_info
    except Exception:
        return False


def detect_hardware(preferred_device: str = "auto") -> HardwareConfig:
    """
    Auto-detect hardware and return optimal configuration.

    Priority order:
    1. CUDA (NVIDIA GPU)
    2. MPS (Apple Silicon)
    3. CPU with OpenVINO (Intel)
    4. CPU fallback

    Args:
        preferred_device: Override auto-detection. One of 'auto', 'cuda', 'mps', 'cpu'.

    Returns:
        HardwareConfig with optimal settings for the detected hardware.
    """
    config = HardwareConfig()
    config.platform_name = f"{platform.system()} {platform.machine()}"
    config.openvino_available = _check_openvino()
    config.coreml_available = _check_coreml()
    config.is_apple_silicon = _is_apple_silicon()
    config.is_intel = _is_intel_cpu()

    # Check CUDA
    cuda_available, gpu_name, gpu_mem = _check_cuda()
    if cuda_available:
        config.is_nvidia = True
        config.gpu_name = gpu_name
        config.gpu_memory_mb = gpu_mem

    # Determine device
    if preferred_device != "auto":
        config.device = preferred_device
    elif cuda_available:
        config.device = "cuda"
    elif _check_mps():
        config.device = "mps"
    else:
        config.device = "cpu"

    # Configure backend and precision based on device
    if config.device == "cuda":
        config.backend = "pytorch"
        config.precision = "fp16"  # FP16 on NVIDIA for speed
        config.num_workers = 4
    elif config.device == "mps":
        config.backend = "pytorch"
        config.precision = "fp32"  # MPS FP16 support is still maturing
        config.num_workers = 2     # macOS has lower multiprocessing overhead
    elif config.is_intel and config.openvino_available:
        config.backend = "openvino"
        config.precision = "fp16"  # OpenVINO FP16 for Intel GPUs
        config.num_workers = 4
    else:
        config.backend = "pytorch"
        config.precision = "fp32"
        config.num_workers = 2

    return config


def get_torch_device(config: Optional[HardwareConfig] = None) -> "torch.device":
    """
    Get a PyTorch device object from hardware config.

    Args:
        config: HardwareConfig instance. If None, auto-detects.

    Returns:
        torch.device for the optimal hardware.
    """
    import torch

    if config is None:
        config = detect_hardware()

    return torch.device(config.device)


if __name__ == "__main__":
    # Quick test: run this file to see detected hardware
    hw = detect_hardware()
    print("=" * 50)
    print("Hardware Detection Results")
    print("=" * 50)
    print(hw.summary())
