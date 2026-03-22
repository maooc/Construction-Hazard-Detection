from __future__ import annotations

import os
import warnings

# Configuration parameters for YOLO Server API

# Whether to use TensorRT for inference
USE_TENSORRT: bool = os.getenv('USE_TENSORRT', 'false').lower() == 'true'

# Whether to use SAHI for sliced inference (only works with .pt models)
USE_SAHI: bool = os.getenv('USE_SAHI', 'false').lower() == 'true'

# Base model variants
MODEL_VARIANTS_ENV: str = os.getenv(
    'MODEL_VARIANTS', 'yolo26x,yolo26l,yolo26m,yolo26s,yolo26n',
)
MODEL_VARIANTS: list[str] = [
    v.strip() for v in MODEL_VARIANTS_ENV.split(',') if v.strip()
]
if not MODEL_VARIANTS:  # Fallback protection
    MODEL_VARIANTS = ['yolo26n']

# Whether to enable lazy loading of models:
# True means models are loaded only when first used
LAZY_LOAD_MODELS: bool = (
    os.getenv('LAZY_LOAD_MODELS', 'true').lower() == 'true'
)

# Maximum number of models allowed in memory simultaneously in lazy loading
# mode (LRU eviction)
MAX_LOADED_MODELS: int = int(os.getenv('MAX_LOADED_MODELS', '5'))

# Whether to preload the smallest model at startup (only in lazy mode)
PRELOAD_SMALLEST: bool = (
    os.getenv('PRELOAD_SMALLEST', 'true').lower() == 'true'
)

# Whether to explicitly call torch.cuda.empty_cache() when releasing/evicting
# models
EXPLICIT_CUDA_CLEANUP: bool = (
    os.getenv('EXPLICIT_CUDA_CLEANUP', 'true').lower() == 'true'
)

# GPU Memory Management Configuration
CUDA_MEMORY_LIMIT_MB: float | None = None
_cuda_limit_mb_str = os.getenv('CUDA_MEMORY_LIMIT_MB', '')
if _cuda_limit_mb_str:
    try:
        CUDA_MEMORY_LIMIT_MB = float(_cuda_limit_mb_str)
    except ValueError:
        pass

CUDA_MEMORY_LIMIT_RATIO: float | None = None
_cuda_limit_ratio_str = os.getenv('CUDA_MEMORY_LIMIT_RATIO', '')
if _cuda_limit_ratio_str:
    try:
        CUDA_MEMORY_LIMIT_RATIO = float(_cuda_limit_ratio_str)
    except ValueError:
        pass

CUDA_FORCE_CPU: bool = os.getenv('CUDA_FORCE_CPU', 'false').lower() == 'true'
CUDA_MEMORY_CHECK_INTERVAL: int = int(
    os.getenv('CUDA_MEMORY_CHECK_INTERVAL', '10')
)

CUDA_MAX_CONCURRENCY: int = int(os.getenv('CUDA_MAX_CONCURRENCY', '4'))
CUDA_MIN_CONCURRENCY: int = int(os.getenv('CUDA_MIN_CONCURRENCY', '1'))
CUDA_CONCURRENCY_STEP: int = int(os.getenv('CUDA_CONCURRENCY_STEP', '1'))

# Configuration validation: SAHI mode enforces .pt file usage and is
# incompatible with TensorRT
if USE_SAHI and USE_TENSORRT:
    warnings.warn(
        'USE_SAHI=True forces .pt model usage, overriding USE_TENSORRT=True',
        UserWarning,
        stacklevel=2,
    )

# Display current configuration
_CONFIG_INFO: str = f"""
🔧 YOLO Server API Configuration:
   • USE_TENSORRT: {USE_TENSORRT}
   • USE_SAHI: {USE_SAHI}
   • Model file format: {'.pt' if USE_SAHI or not USE_TENSORRT else '.engine'}
   • Inference method: {
    'SAHI slicing' if USE_SAHI else
    'TensorRT' if USE_TENSORRT else
    'Standard YOLO'
}
   • Model variants: {', '.join(MODEL_VARIANTS)}
   • GPU Memory Limit (MB): {CUDA_MEMORY_LIMIT_MB or 'not set'}
   • GPU Memory Limit (Ratio): {CUDA_MEMORY_LIMIT_RATIO or 'not set'}
   • Force CPU: {CUDA_FORCE_CPU}
   • Max Concurrency: {CUDA_MAX_CONCURRENCY}
   • Min Concurrency: {CUDA_MIN_CONCURRENCY}
   • Concurrency Step: {CUDA_CONCURRENCY_STEP}
"""

print(_CONFIG_INFO)

# Type hints and docstrings added for clarity and maintainability


def get_model_variants() -> list[str]:
    """Retrieve the list of model variants from the environment variable.

    Returns:
        list[str]: A list of model variant names.
    """
    return MODEL_VARIANTS


def is_lazy_loading_enabled() -> bool:
    """Check if lazy loading of models is enabled.

    Returns:
        bool: True if lazy loading is enabled, False otherwise.
    """
    return LAZY_LOAD_MODELS


def get_max_loaded_models() -> int:
    """Get the maximum number of models allowed in memory simultaneously.

    Returns:
        int: The maximum number of models.
    """
    return MAX_LOADED_MODELS


def should_preload_smallest_model() -> bool:
    """Determine if the smallest model should be preloaded at startup.

    Returns:
        bool: True if the smallest model should be preloaded, False otherwise.
    """
    return PRELOAD_SMALLEST


def should_cleanup_cuda_cache() -> bool:
    """Check if explicit CUDA cache cleanup is enabled.

    Returns:
        bool: True if CUDA cache cleanup is enabled, False otherwise.
    """
    return EXPLICIT_CUDA_CLEANUP


def get_cuda_memory_limit_mb() -> float | None:
    """Get the CUDA memory limit in megabytes.

    Returns:
        float | None: The memory limit in MB, or None if not set.
    """
    return CUDA_MEMORY_LIMIT_MB


def get_cuda_memory_limit_ratio() -> float | None:
    """Get the CUDA memory limit as a ratio of total GPU memory.

    Returns:
        float | None: The memory limit ratio (0.0-1.0), or None if not set.
    """
    return CUDA_MEMORY_LIMIT_RATIO


def is_cuda_force_cpu() -> bool:
    """Check if CPU inference is forced.

    Returns:
        bool: True if CPU inference is forced, False otherwise.
    """
    return CUDA_FORCE_CPU


def get_cuda_memory_check_interval() -> int:
    """Get the interval between memory checks in frames.

    Returns:
        int: The check interval in frames.
    """
    return CUDA_MEMORY_CHECK_INTERVAL


def get_cuda_max_concurrency() -> int:
    """Get the maximum concurrency for inference.

    Returns:
        int: The maximum concurrency level.
    """
    return CUDA_MAX_CONCURRENCY


def get_cuda_min_concurrency() -> int:
    """Get the minimum concurrency for inference.

    Returns:
        int: The minimum concurrency level.
    """
    return CUDA_MIN_CONCURRENCY


def get_cuda_concurrency_step() -> int:
    """Get the step size for concurrency adjustment.

    Returns:
        int: The concurrency step size.
    """
    return CUDA_CONCURRENCY_STEP
