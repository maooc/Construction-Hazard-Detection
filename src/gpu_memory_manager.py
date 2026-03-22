from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from enum import Enum
from typing import Any
from typing import Callable
from typing import Optional
from typing import TypeVar

logger = logging.getLogger(__name__)

T = TypeVar('T')

CUDA_AVAILABLE = False
TORCH_AVAILABLE = False

try:
    import torch
    TORCH_AVAILABLE = True
    CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:
    pass


class InferenceDevice(Enum):
    GPU = "cuda"
    CPU = "cpu"
    AUTO = "auto"


class MemoryStatus(Enum):
    OK = "ok"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class GPUMemoryInfo:
    allocated_mb: float
    reserved_mb: float
    total_mb: float
    free_mb: float
    usage_ratio: float

    def __str__(self) -> str:
        return (
            f"GPU Memory: {self.allocated_mb:.1f}MB allocated, "
            f"{self.reserved_mb:.1f}MB reserved, "
            f"{self.free_mb:.1f}MB free / {self.total_mb:.1f}MB total "
            f"({self.usage_ratio * 100:.1f}% used)"
        )


@dataclass
class MemoryThresholds:
    limit_mb: Optional[float]
    limit_ratio: Optional[float]
    warning_ratio: float
    critical_ratio: float
    max_concurrency: int
    min_concurrency: int
    concurrency_step: int

    @classmethod
    def from_env(cls) -> "MemoryThresholds":
        limit_mb = None
        limit_ratio = None

        limit_mb_str = os.getenv("CUDA_MEMORY_LIMIT_MB", "")
        if limit_mb_str:
            try:
                limit_mb = float(limit_mb_str)
                if limit_mb <= 0:
                    logger.warning(
                        f"CUDA_MEMORY_LIMIT_MB must be positive, got {limit_mb}"
                    )
                    limit_mb = None
            except ValueError:
                logger.warning(
                    f"Invalid CUDA_MEMORY_LIMIT_MB value: {limit_mb_str}"
                )

        limit_ratio_str = os.getenv("CUDA_MEMORY_LIMIT_RATIO", "")
        if limit_ratio_str:
            try:
                limit_ratio = float(limit_ratio_str)
                if not 0 < limit_ratio <= 1:
                    logger.warning(
                        f"CUDA_MEMORY_LIMIT_RATIO must be in (0, 1], "
                        f"got {limit_ratio}"
                    )
                    limit_ratio = None
            except ValueError:
                logger.warning(
                    f"Invalid CUDA_MEMORY_LIMIT_RATIO value: {limit_ratio_str}"
                )

        warning_ratio = 0.7
        critical_ratio = 0.9

        max_concurrency = int(os.getenv("CUDA_MAX_CONCURRENCY", "4"))
        min_concurrency = int(os.getenv("CUDA_MIN_CONCURRENCY", "1"))
        concurrency_step = int(os.getenv("CUDA_CONCURRENCY_STEP", "1"))

        return cls(
            limit_mb=limit_mb,
            limit_ratio=limit_ratio,
            warning_ratio=warning_ratio,
            critical_ratio=critical_ratio,
            max_concurrency=max_concurrency,
            min_concurrency=min_concurrency,
            concurrency_step=concurrency_step,
        )


class GPUMemoryManager:
    """
    GPU memory monitor and adaptive inference device selector.

    This class monitors CUDA memory usage and automatically switches between
    GPU and CPU inference when memory thresholds are exceeded.

    Environment Variables:
        CUDA_MEMORY_LIMIT_MB: Absolute memory limit in megabytes.
        CUDA_MEMORY_LIMIT_RATIO: Memory limit as ratio of total GPU memory (0-1).
        CUDA_FORCE_CPU: If set to 'true', forces CPU inference.

    Usage:
        manager = GPUMemoryManager()
        device = manager.get_inference_device()
        model = load_model(device)
    """

    _instance: Optional["GPUMemoryManager"] = None
    _initialized: bool = False

    def __new__(cls) -> "GPUMemoryManager":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        if GPUMemoryManager._initialized:
            return

        self._thresholds = MemoryThresholds.from_env()
        self._force_cpu = os.getenv("CUDA_FORCE_CPU", "false").lower() == "true"
        self._current_device = InferenceDevice.GPU if self._should_use_gpu() else InferenceDevice.CPU
        self._fallback_count = 0
        self._last_check_frame = 0
        self._check_interval = int(os.getenv("CUDA_MEMORY_CHECK_INTERVAL", "10"))
        self._current_concurrency = self._thresholds.max_concurrency

        self._log_initialization()
        GPUMemoryManager._initialized = True

    def _should_use_gpu(self) -> bool:
        if self._force_cpu:
            logger.info("CUDA_FORCE_CPU is set, forcing CPU inference")
            return False
        if not TORCH_AVAILABLE:
            logger.info("PyTorch not available, falling back to CPU")
            return False
        if not CUDA_AVAILABLE:
            logger.info("CUDA not available, falling back to CPU")
            return False
        return True

    def _log_initialization(self) -> None:
        status_parts = [
            f"PyTorch available: {TORCH_AVAILABLE}",
            f"CUDA available: {CUDA_AVAILABLE}",
        ]

        if CUDA_AVAILABLE and TORCH_AVAILABLE:
            import torch
            device_count = torch.cuda.device_count()
            if device_count > 0:
                device_name = torch.cuda.get_device_name(0)
                total_memory = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
                status_parts.extend([
                    f"GPU: {device_name}",
                    f"Total VRAM: {total_memory:.0f}MB",
                ])

        status_parts.extend([
            f"Memory limit (MB): {self._thresholds.limit_mb or 'not set'}",
            f"Memory limit (ratio): {self._thresholds.limit_ratio or 'not set'}",
            f"Force CPU: {self._force_cpu}",
            f"Current device: {self._current_device.value}",
        ])

        logger.info("GPUMemoryManager initialized:\n  " + "\n  ".join(status_parts))

    def get_memory_info(self) -> Optional[GPUMemoryInfo]:
        if not TORCH_AVAILABLE or not CUDA_AVAILABLE:
            return None

        try:
            import torch

            allocated = torch.cuda.memory_allocated(0) / (1024 ** 2)
            reserved = torch.cuda.memory_reserved(0) / (1024 ** 2)
            total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)

            free, total_from_api = torch.cuda.mem_get_info(0)
            free_mb = free / (1024 ** 2)
            total_mb = total_from_api / (1024 ** 2)

            usage_ratio = allocated / total_mb if total_mb > 0 else 0

            return GPUMemoryInfo(
                allocated_mb=allocated,
                reserved_mb=reserved,
                total_mb=total_mb,
                free_mb=free_mb,
                usage_ratio=usage_ratio,
            )
        except Exception as e:
            logger.warning(f"Failed to get GPU memory info: {e}")
            return None

    def check_memory_status(self) -> MemoryStatus:
        mem_info = self.get_memory_info()
        if mem_info is None:
            return MemoryStatus.OK

        if self._thresholds.limit_mb is not None:
            if mem_info.allocated_mb >= self._thresholds.limit_mb:
                return MemoryStatus.CRITICAL

        if self._thresholds.limit_ratio is not None:
            if mem_info.usage_ratio >= self._thresholds.limit_ratio:
                return MemoryStatus.CRITICAL

        if mem_info.usage_ratio >= self._thresholds.critical_ratio:
            return MemoryStatus.CRITICAL

        if mem_info.usage_ratio >= self._thresholds.warning_ratio:
            return MemoryStatus.WARNING

        return MemoryStatus.OK

    def should_fallback_to_cpu(self) -> bool:
        if not self._should_use_gpu():
            return True

        status = self.check_memory_status()

        if status == MemoryStatus.CRITICAL:
            mem_info = self.get_memory_info()
            logger.warning(
                f"GPU memory critical! {mem_info}. "
                f"Switching to CPU inference."
            )
            return True

        if status == MemoryStatus.WARNING:
            mem_info = self.get_memory_info()
            logger.warning(
                f"GPU memory warning: {mem_info}. "
                f"Consider reducing batch size or concurrent requests."
            )

        return False

    def get_inference_device(self, frame_count: Optional[int] = None) -> InferenceDevice:
        if self._force_cpu:
            return InferenceDevice.CPU

        if not self._should_use_gpu():
            return InferenceDevice.CPU

        if frame_count is not None:
            if frame_count - self._last_check_frame < self._check_interval:
                return self._current_device
            self._last_check_frame = frame_count

        if self.should_fallback_to_cpu():
            if self._current_device == InferenceDevice.GPU:
                self._fallback_count += 1
                logger.info(
                    f"Falling back to CPU inference (fallback #{self._fallback_count})"
                )
            self._current_device = InferenceDevice.CPU
        else:
            if self._current_device == InferenceDevice.CPU and self._fallback_count > 0:
                mem_info = self.get_memory_info()
                logger.info(
                    f"GPU memory recovered, switching back to GPU. {mem_info}"
                )
            self._current_device = InferenceDevice.GPU

        return self._current_device

    def get_torch_device(self) -> str:
        device = self.get_inference_device()
        return device.value

    def try_gpu_operation(
        self,
        operation: Callable[..., T],
        fallback: Callable[..., T],
        *args: Any,
        **kwargs: Any,
    ) -> T:
        if self.should_fallback_to_cpu():
            logger.info("Using CPU fallback for operation")
            return fallback(*args, **kwargs)

        try:
            return operation(*args, **kwargs)
        except RuntimeError as e:
            if "CUDA out of memory" in str(e) or "out of memory" in str(e).lower():
                mem_info = self.get_memory_info()
                logger.warning(
                    f"CUDA OOM error encountered. {mem_info}. "
                    f"Switching to CPU fallback."
                )
                self._current_device = InferenceDevice.CPU
                self._fallback_count += 1
                self._try_clear_cuda_cache()
                return fallback(*args, **kwargs)
            raise

    def _try_clear_cuda_cache(self) -> None:
        if not TORCH_AVAILABLE or not CUDA_AVAILABLE:
            return

        try:
            import torch
            torch.cuda.empty_cache()
            logger.info("CUDA cache cleared")
        except Exception as e:
            logger.warning(f"Failed to clear CUDA cache: {e}")

    def reset_device_preference(self) -> None:
        if self._force_cpu:
            return

        if self._should_use_gpu():
            self._current_device = InferenceDevice.GPU
            logger.info("Reset device preference to GPU")

    @property
    def current_device(self) -> InferenceDevice:
        return self._current_device

    @property
    def fallback_count(self) -> int:
        return self._fallback_count

    @property
    def is_cuda_available(self) -> bool:
        return CUDA_AVAILABLE

    @property
    def is_torch_available(self) -> bool:
        return TORCH_AVAILABLE

    @property
    def current_concurrency(self) -> int:
        return self._current_concurrency

    @property
    def max_concurrency(self) -> int:
        return self._thresholds.max_concurrency

    @property
    def min_concurrency(self) -> int:
        return self._thresholds.min_concurrency

    def get_adaptive_concurrency(self) -> int:
        """
        Get the recommended concurrency level based on current GPU memory status.

        This method is designed for TensorRT mode where CPU fallback is not possible.
        Instead of switching to CPU, it reduces concurrency to lower memory pressure.

        Returns:
            Recommended concurrency level (between min_concurrency and max_concurrency).
        """
        if not self._should_use_gpu():
            return self._thresholds.min_concurrency

        mem_info = self.get_memory_info()
        if mem_info is None:
            return self._current_concurrency

        if self._thresholds.limit_mb is not None:
            if mem_info.allocated_mb >= self._thresholds.limit_mb:
                return self._reduce_concurrency()

        if self._thresholds.limit_ratio is not None:
            if mem_info.usage_ratio >= self._thresholds.limit_ratio:
                return self._reduce_concurrency()

        if mem_info.usage_ratio >= self._thresholds.critical_ratio:
            return self._reduce_concurrency()

        if mem_info.usage_ratio >= self._thresholds.warning_ratio:
            logger.warning(
                f"GPU memory warning at {mem_info.usage_ratio * 100:.1f}%. "
                f"Current concurrency: {self._current_concurrency}"
            )

        if mem_info.usage_ratio < self._thresholds.warning_ratio * 0.8:
            self._increase_concurrency()

        return self._current_concurrency

    def _reduce_concurrency(self) -> int:
        """Reduce concurrency by the configured step."""
        old_concurrency = self._current_concurrency
        self._current_concurrency = max(
            self._thresholds.min_concurrency,
            self._current_concurrency - self._thresholds.concurrency_step
        )
        if self._current_concurrency < old_concurrency:
            mem_info = self.get_memory_info()
            logger.warning(
                f"GPU memory pressure detected. {mem_info}. "
                f"Reducing concurrency: {old_concurrency} -> {self._current_concurrency}"
            )
        return self._current_concurrency

    def _increase_concurrency(self) -> int:
        """Increase concurrency by the configured step if memory allows."""
        old_concurrency = self._current_concurrency
        self._current_concurrency = min(
            self._thresholds.max_concurrency,
            self._current_concurrency + self._thresholds.concurrency_step
        )
        if self._current_concurrency > old_concurrency:
            mem_info = self.get_memory_info()
            logger.info(
                f"GPU memory recovered. {mem_info}. "
                f"Increasing concurrency: {old_concurrency} -> {self._current_concurrency}"
            )
        return self._current_concurrency

    def reset_concurrency(self) -> None:
        """Reset concurrency to maximum allowed value."""
        self._current_concurrency = self._thresholds.max_concurrency
        logger.info(f"Reset concurrency to maximum: {self._current_concurrency}")

    def is_tensorrt_mode(self) -> bool:
        """
        Check if TensorRT mode is active.

        In TensorRT mode, CPU fallback is not available, so concurrency
        reduction is the primary degradation strategy.

        Returns:
            True if TensorRT mode is detected, False otherwise.
        """
        try:
            from examples.YOLO_server_api.backend.config import USE_TENSORRT, USE_SAHI
            return USE_TENSORRT and not USE_SAHI
        except ImportError:
            return False

    def get_degradation_strategy(self) -> str:
        """
        Determine the appropriate degradation strategy based on configuration.

        Returns:
            'cpu_fallback' for standard PyTorch/SAHI modes.
            'concurrency_reduction' for TensorRT mode.
        """
        if self.is_tensorrt_mode():
            return 'concurrency_reduction'
        return 'cpu_fallback'


def get_gpu_memory_manager() -> GPUMemoryManager:
    return GPUMemoryManager()


def get_inference_device_str() -> str:
    return get_gpu_memory_manager().get_torch_device()
