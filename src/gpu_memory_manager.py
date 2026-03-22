from __future__ import annotations

import os
import logging
import threading
import time
from enum import Enum
from typing import Optional, Tuple, Dict, Any

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class DeviceType(Enum):
    """Enum for device types."""
    CPU = "cpu"
    CUDA = "cuda"
    MPS = "mps"


class InferenceMode(Enum):
    """推理模式枚举。"""
    NORMAL = "normal"          # 正常 GPU 推理
    REDUCED_BATCH = "reduced_batch"  # 降低 batch 大小
    REDUCED_CONCURRENCY = "reduced_concurrency"  # 降低并发
    CPU_FALLBACK = "cpu_fallback"  # 切换到 CPU


class GPUMemoryManager:
    """
    GPU 显存管理器，用于持续监控 CUDA 显存使用情况并自动降级。
    
    功能特性:
    1. 持续监控 CUDA 显存占用，超出阈值则自动降级
    2. 优先切换到 CPU 推理；对于 TensorRT 等 CPU 不兼容的推理路径，
       通过降低 batch 或并发完成自动降级
    3. 支持通过环境变量配置阈值 (CUDA_MEMORY_LIMIT_MB 或 CUDA_MEMORY_LIMIT_RATIO)
    4. 降级或恢复时输出清晰日志
    5. 若 torch/cuda 不可用则优雅降级到 CPU
    6. 与 SAHI 和 TensorRT 分支兼容
    """
    
    def __init__(
        self,
        memory_limit_mb: Optional[int] = None,
        memory_limit_ratio: Optional[float] = None,
        device_id: int = 0,
        logger: Optional[logging.Logger] = None,
        monitor_interval: float = 1.0,  # 监控间隔（秒）
    ):
        """
        初始化 GPU 显存管理器。
        
        Args:
            memory_limit_mb: CUDA 显存阈值 (MB)，超过则触发降级
            memory_limit_ratio: CUDA 显存使用率阈值 (0.0-1.0)，超过则触发降级
            device_id: GPU 设备 ID
            logger: 日志记录器实例
            monitor_interval: 显存监控间隔（秒）
        """
        self._logger = logger or logging.getLogger(__name__)
        self._device_id = device_id
        self._current_device: DeviceType = DeviceType.CPU
        self._inference_mode: InferenceMode = InferenceMode.NORMAL
        self._last_check_memory: float = 0.0
        self._monitor_interval = monitor_interval
        self._monitor_thread: Optional[threading.Thread] = None
        self._stop_monitor = threading.Event()
        self._degradation_history: list = []
        self._consecutive_high_memory_count = 0
        self._consecutive_low_memory_count = 0
        
        # 降级状态标志
        self._is_degraded = False
        self._degradation_level = 0  # 0: 正常, 1: 降低并发, 2: 降低 batch, 3: CPU
        
        # 并发控制
        self._max_concurrency = 4  # 默认最大并发数
        self._current_concurrency = 4
        
        # Batch 大小控制
        self._max_batch_size = 8  # 默认最大 batch
        self._current_batch_size = 8
        
        # 从环境变量加载配置或使用默认值
        self._memory_limit_mb = self._get_memory_limit_mb(memory_limit_mb)
        self._memory_limit_ratio = self._get_memory_limit_ratio(memory_limit_ratio)
        
        # 初始化设备状态
        self._initialize_device()
        
        # 启动持续监控线程
        self._start_memory_monitor()
        
    def _get_memory_limit_mb(self, provided_value: Optional[int]) -> int:
        """从环境变量获取或设置显存阈值 (MB)。"""
        if provided_value is not None:
            return max(0, provided_value)
        
        env_value = os.getenv('CUDA_MEMORY_LIMIT_MB')
        if env_value is not None:
            try:
                return max(0, int(env_value))
            except (ValueError, TypeError):
                self._logger.warning(
                    f"无效的 CUDA_MEMORY_LIMIT_MB 值: {env_value}，使用默认值"
                )
        
        # 默认值：8000 MB
        return 8000
    
    def _get_memory_limit_ratio(self, provided_value: Optional[float]) -> float:
        """从环境变量获取或设置显存使用率阈值。"""
        if provided_value is not None:
            return max(0.0, min(1.0, provided_value))
        
        env_value = os.getenv('CUDA_MEMORY_LIMIT_RATIO')
        if env_value is not None:
            try:
                return max(0.0, min(1.0, float(env_value)))
            except (ValueError, TypeError):
                self._logger.warning(
                    f"无效的 CUDA_MEMORY_LIMIT_RATIO 值: {env_value}，使用默认值"
                )
        
        # 默认值：0.8 (80%)
        return 0.8
    
    def _initialize_device(self) -> None:
        """初始化设备状态，检测可用的 GPU。"""
        if not TORCH_AVAILABLE:
            self._logger.info("Torch 不可用，使用 CPU 进行推理")
            self._current_device = DeviceType.CPU
            return
        
        if not torch.cuda.is_available():
            self._logger.info("CUDA 不可用，使用 CPU 进行推理")
            self._current_device = DeviceType.CPU
            return
        
        try:
            # 检查设备是否可用
            _ = torch.cuda.get_device_properties(self._device_id)
            self._current_device = DeviceType.CUDA
            self._logger.info(f"初始化 GPU 管理器，设备: cuda:{self._device_id}")
            self._log_memory_status()
        except Exception as e:
            self._logger.warning(
                f"无法访问 cuda:{self._device_id}: {e}，使用 CPU 进行推理"
            )
            self._current_device = DeviceType.CPU
    
    def _log_memory_status(self) -> None:
        """记录当前显存使用状态。"""
        if self._current_device != DeviceType.CUDA:
            return
        
        try:
            allocated = torch.cuda.memory_allocated(self._device_id) / 1024**2
            reserved = torch.cuda.memory_reserved(self._device_id) / 1024**2
            total = torch.cuda.get_device_properties(self._device_id).total_memory / 1024**2
            
            self._logger.debug(
                f"CUDA 显存状态 - 已分配: {allocated:.1f} MB, "
                f"已保留: {reserved:.1f} MB, "
                f"总显存: {total:.1f} MB, "
                f"使用率: {allocated/total:.1%}"
            )
        except Exception as e:
            self._logger.debug(f"无法获取显存状态: {e}")
    
    def get_memory_usage(self) -> Tuple[float, float, float]:
        """
        获取当前显存使用情况。
        
        Returns:
            Tuple[已分配显存 (MB), 已保留显存 (MB), 总显存 (MB)]
            如果不是 CUDA 设备，返回 (0, 0, 0)
        """
        if (
            not TORCH_AVAILABLE
            or not torch.cuda.is_available()
            or self._current_device != DeviceType.CUDA
        ):
            return (0.0, 0.0, 0.0)
        
        try:
            allocated = torch.cuda.memory_allocated(self._device_id) / 1024**2
            reserved = torch.cuda.memory_reserved(self._device_id) / 1024**2
            total = torch.cuda.get_device_properties(self._device_id).total_memory / 1024**2
            return (allocated, reserved, total)
        except Exception as e:
            self._logger.debug(f"获取显存使用情况失败: {e}")
            return (0.0, 0.0, 0.0)
    
    def should_use_cpu(self) -> bool:
        """
        检查是否应该切换到 CPU 推理。
        
        Returns:
            True 如果显存超过阈值或 CUDA 不可用，否则 False
        """
        # 如果当前设备不是 CUDA，直接返回 True
        if self._current_device != DeviceType.CUDA:
            return True
        
        try:
            allocated, reserved, total = self.get_memory_usage()
            
            if total == 0:
                return True
            
            # 检查是否超过任一阈值
            over_mb_limit = allocated > self._memory_limit_mb
            over_ratio_limit = (allocated / total) > self._memory_limit_ratio
            
            if over_mb_limit or over_ratio_limit:
                if over_mb_limit:
                    self._logger.warning(
                        f"CUDA 显存超过阈值 ({allocated:.1f} MB > {self._memory_limit_mb} MB)，"
                        f"切换到 CPU 推理"
                    )
                else:
                    self._logger.warning(
                        f"CUDA 显存使用率超过阈值 ({allocated/total:.1%} > {self._memory_limit_ratio:.1%})，"
                        f"切换到 CPU 推理"
                    )
                return True
            
            return False
            
        except Exception as e:
            self._logger.warning(f"检查显存使用失败: {e}，切换到 CPU 推理")
            return True
    
    def get_optimal_device(self) -> str:
        """
        获取最优推理设备。
        
        Returns:
            设备字符串，如 'cuda:0' 或 'cpu'
        """
        if self.should_use_cpu():
            return "cpu"
        return f"cuda:{self._device_id}"
    
    def get_torch_device(self) -> torch.device:
        """
        获取 PyTorch 设备对象。
        
        Returns:
            torch.device 对象
        """
        if not TORCH_AVAILABLE:
            return torch.device("cpu")
        
        if self.should_use_cpu():
            return torch.device("cpu")
        
        return torch.device(f"cuda:{self._device_id}")
    
    def _start_memory_monitor(self) -> None:
        """启动持续显存监控线程。"""
        if (
            not TORCH_AVAILABLE
            or not torch.cuda.is_available()
            or self._current_device != DeviceType.CUDA
        ):
            return
        
        self._monitor_thread = threading.Thread(
            target=self._memory_monitor_loop,
            daemon=True,
            name="GPU-Memory-Monitor"
        )
        self._monitor_thread.start()
        self._logger.info("CUDA 显存持续监控线程已启动")
    
    def _memory_monitor_loop(self) -> None:
        """持续监控显存使用情况的循环。"""
        while not self._stop_monitor.is_set():
            try:
                allocated, reserved, total = self.get_memory_usage()
                
                if total > 0:
                    self._check_and_handle_degradation(allocated, total)
                    self._check_and_handle_recovery(allocated, total)
                
                time.sleep(self._monitor_interval)
                
            except Exception as e:
                self._logger.debug(f"显存监控循环出错: {e}")
                time.sleep(self._monitor_interval)
    
    def _check_and_handle_degradation(self, allocated: float, total: float) -> None:
        """检查显存使用并在需要时执行降级。"""
        over_mb_limit = allocated > self._memory_limit_mb
        over_ratio_limit = (allocated / total) > self._memory_limit_ratio
        
        if over_mb_limit or over_ratio_limit:
            self._consecutive_high_memory_count += 1
            self._consecutive_low_memory_count = 0
            
            # 连续3次检测到高显存才触发降级，避免波动
            if self._consecutive_high_memory_count >= 3 and not self._is_degraded:
                self._execute_degradation(allocated, total, over_mb_limit, over_ratio_limit)
        else:
            self._consecutive_high_memory_count = 0
    
    def _check_and_handle_recovery(self, allocated: float, total: float) -> None:
        """检查显存使用并在可能时恢复性能。"""
        under_mb_limit = allocated < (self._memory_limit_mb * 0.7)
        under_ratio_limit = (allocated / total) < (self._memory_limit_ratio * 0.7)
        
        if under_mb_limit and under_ratio_limit and self._is_degraded:
            self._consecutive_low_memory_count += 1
            
            # 连续5次检测到显存充足才恢复，避免抖动
            if self._consecutive_low_memory_count >= 5:
                self._execute_recovery(allocated, total)
        else:
            self._consecutive_low_memory_count = 0
    
    def _execute_degradation(
        self, 
        allocated: float, 
        total: float, 
        over_mb_limit: bool, 
        over_ratio_limit: bool
    ) -> None:
        """执行降级策略。
        
        降级优先级:
        1. 先尝试降低并发 (如果当前并发 > 1)
        2. 再尝试降低 batch 大小
        3. 最后切换到 CPU (对于支持 CPU 的推理路径)
        """
        self._is_degraded = True
        self._degradation_history.append({
            'timestamp': time.time(),
            'allocated': allocated,
            'total': total,
            'level_before': self._degradation_level
        })
        
        # 确定降级原因
        reason = (
            f"显存 {allocated:.1f} MB > {self._memory_limit_mb} MB" 
            if over_mb_limit else
            f"显存使用率 {(allocated/total):.1%} > {self._memory_limit_ratio:.0%}"
        )
        
        # 按优先级执行降级
        if self._degradation_level == 0 and self._current_concurrency > 1:
            # 降级级别 1: 降低并发
            self._current_concurrency = max(1, self._current_concurrency // 2)
            self._degradation_level = 1
            self._inference_mode = InferenceMode.REDUCED_CONCURRENCY
            self._logger.warning(
                f"[降级] {reason}，降低并发到 {self._current_concurrency}"
            )
        elif self._degradation_level <= 1 and self._current_batch_size > 1:
            # 降级级别 2: 降低 batch 大小
            self._current_batch_size = max(1, self._current_batch_size // 2)
            self._degradation_level = 2
            self._inference_mode = InferenceMode.REDUCED_BATCH
            self._logger.warning(
                f"[降级] {reason}，降低 batch 大小到 {self._current_batch_size}"
            )
        elif self._degradation_level <= 2:
            # 降级级别 3: 切换到 CPU
            self._degradation_level = 3
            self._inference_mode = InferenceMode.CPU_FALLBACK
            self._logger.warning(
                f"[降级] {reason}，切换到 CPU 推理"
            )
    
    def _execute_recovery(self, allocated: float, total: float) -> None:
        """执行恢复策略，逐步恢复性能。"""
        if self._degradation_level >= 3:
            # 从 CPU 恢复到 GPU
            self._degradation_level = 2
            self._inference_mode = InferenceMode.REDUCED_BATCH
            self._logger.info(
                f"[恢复] 显存充足 ({allocated:.1f} MB, {(allocated/total):.1%})，"
                f"恢复到 GPU 推理 (batch={self._current_batch_size})"
            )
        elif self._degradation_level == 2 and self._current_batch_size < self._max_batch_size:
            # 恢复 batch 大小
            self._current_batch_size = min(
                self._max_batch_size, 
                self._current_batch_size * 2
            )
            if self._current_batch_size == self._max_batch_size:
                self._degradation_level = 1
                self._inference_mode = InferenceMode.REDUCED_CONCURRENCY
            self._logger.info(
                f"[恢复] 显存充足，增加 batch 大小到 {self._current_batch_size}"
            )
        elif self._degradation_level == 1 and self._current_concurrency < self._max_concurrency:
            # 恢复并发
            self._current_concurrency = min(
                self._max_concurrency, 
                self._current_concurrency * 2
            )
            if self._current_concurrency == self._max_concurrency:
                self._degradation_level = 0
                self._inference_mode = InferenceMode.NORMAL
                self._is_degraded = False
                self._logger.info(
                    "[恢复] 显存充足，所有降级策略已解除，恢复正常推理模式"
                )
            else:
                self._logger.info(
                    f"[恢复] 显存充足，增加并发到 {self._current_concurrency}"
                )
    
    def empty_cache(self) -> None:
        """清空 CUDA 缓存以释放显存。"""
        if (
            not TORCH_AVAILABLE
            or not torch.cuda.is_available()
            or self._current_device != DeviceType.CUDA
        ):
            return
        
        try:
            torch.cuda.empty_cache()
            self._logger.debug("CUDA 缓存已清空")
        except Exception as e:
            self._logger.debug(f"清空 CUDA 缓存失败: {e}")
    
    @property
    def current_device(self) -> str:
        """获取当前设备类型。"""
        return self._current_device.value
    
    @property
    def is_cuda_available(self) -> bool:
        """检查 CUDA 是否可用。"""
        return (
            TORCH_AVAILABLE
            and torch.cuda.is_available()
            and self._current_device == DeviceType.CUDA
        )
    
    @property
    def memory_limit_mb(self) -> int:
        """获取显存阈值 (MB)。"""
        return self._memory_limit_mb
    
    @property
    def memory_limit_ratio(self) -> float:
        """获取显存使用率阈值。"""
        return self._memory_limit_ratio
    
    @property
    def inference_mode(self) -> str:
        """获取当前推理模式。"""
        return self._inference_mode.value
    
    @property
    def is_degraded(self) -> bool:
        """检查是否处于降级状态。"""
        return self._is_degraded
    
    @property
    def degradation_level(self) -> int:
        """获取当前降级级别。"""
        return self._degradation_level
    
    @property
    def current_batch_size(self) -> int:
        """获取当前推荐的 batch 大小。"""
        return self._current_batch_size
    
    @property
    def current_concurrency(self) -> int:
        """获取当前推荐的并发数。"""
        return self._current_concurrency
    
    @property
    def max_batch_size(self) -> int:
        """获取最大 batch 大小配置。"""
        return self._max_batch_size
    
    @max_batch_size.setter
    def max_batch_size(self, value: int) -> None:
        """设置最大 batch 大小。"""
        self._max_batch_size = max(1, value)
        if not self._is_degraded:
            self._current_batch_size = self._max_batch_size
    
    @property
    def max_concurrency(self) -> int:
        """获取最大并发数配置。"""
        return self._max_concurrency
    
    @max_concurrency.setter
    def max_concurrency(self, value: int) -> None:
        """设置最大并发数。"""
        self._max_concurrency = max(1, value)
        if not self._is_degraded:
            self._current_concurrency = self._max_concurrency
    
    def stop_monitor(self) -> None:
        """停止显存监控线程。"""
        if self._monitor_thread and self._monitor_thread.is_alive():
            self._stop_monitor.set()
            self._monitor_thread.join(timeout=2.0)
            self._logger.info("CUDA 显存监控线程已停止")
    
    def force_check(self) -> Dict[str, Any]:
        """强制执行一次显存检查并返回状态。"""
        allocated, reserved, total = self.get_memory_usage()
        
        if total == 0:
            return {
                'device': 'cpu',
                'allocated_mb': 0,
                'reserved_mb': 0,
                'total_mb': 0,
                'usage_ratio': 0,
                'should_use_cpu': True,
                'is_degraded': False,
                'degradation_level': 0,
                'inference_mode': 'normal',
                'current_batch_size': 1,
                'current_concurrency': 1
            }
        
        usage_ratio = allocated / total if total > 0 else 0
        should_switch_cpu = self.should_use_cpu()
        
        return {
            'device': f'cuda:{self._device_id}',
            'allocated_mb': round(allocated, 1),
            'reserved_mb': round(reserved, 1),
            'total_mb': round(total, 1),
            'usage_ratio': round(usage_ratio, 3),
            'should_use_cpu': should_switch_cpu,
            'is_degraded': self._is_degraded,
            'degradation_level': self._degradation_level,
            'inference_mode': self._inference_mode.value,
            'current_batch_size': self._current_batch_size,
            'current_concurrency': self._current_concurrency,
            'memory_limit_mb': self._memory_limit_mb,
            'memory_limit_ratio': self._memory_limit_ratio
        }
    
    def get_inference_parameters(
        self, 
        use_tensorrt: bool = False,
        use_sahi: bool = False
    ) -> Dict[str, Any]:
        """
        根据当前状态获取推理参数，特别处理 TensorRT 和 SAHI 场景。
        
        Args:
            use_tensorrt: 是否使用 TensorRT
            use_sahi: 是否使用 SAHI
            
        Returns:
            包含设备、batch_size、concurrency 的参数字典
        """
        # 检查 CUDA 是否真正可用
        cuda_available = (
            TORCH_AVAILABLE 
            and torch.cuda.is_available() 
            and self._current_device == DeviceType.CUDA
        )
        
        # 检查是否需要降级（仅在 CUDA 可用时才考虑降级）
        need_cpu_fallback = self.should_use_cpu()
        
        if cuda_available and need_cpu_fallback:
            # 真正的降级场景：CUDA 可用但显存不足
            if use_tensorrt:
                # 对于 TensorRT，不切换到 CPU，而是使用最低的 batch 和并发
                self._logger.info(
                    "[TensorRT 模式] 显存不足，但 TensorRT 不支持 CPU 推理，"
                    f"使用最低配置: batch={1}, concurrency={1}"
                )
                return {
                    'device': f'cuda:{self._device_id}',
                    'batch_size': 1,
                    'concurrency': 1,
                    'is_degraded': True,
                    'degradation_reason': 'memory_exceeded_tensorrt_fallback'
                }
            else:
                # 对于普通推理路径，切换到 CPU
                return {
                    'device': 'cpu',
                    'batch_size': self._current_batch_size,
                    'concurrency': self._current_concurrency,
                    'is_degraded': True,
                    'degradation_reason': 'memory_exceeded_cpu_fallback'
                }
        
        # 正常场景：CUDA 不可用（使用 CPU）或 CUDA 可用且显存充足
        device = f'cuda:{self._device_id}' if cuda_available else 'cpu'
        
        # 只有在 CUDA 可用时才标记降级状态
        is_degraded = self._is_degraded if cuda_available else False
        
        return {
            'device': device,
            'batch_size': self._current_batch_size,
            'concurrency': self._current_concurrency,
            'is_degraded': is_degraded,
            'degradation_reason': None if not is_degraded else 'memory_exceeded_cpu_fallback'
        }
    
    def __del__(self) -> None:
        """析构函数，确保监控线程停止。"""
        self.stop_monitor()


# 全局单例实例
_gpu_memory_manager: Optional[GPUMemoryManager] = None


def get_gpu_memory_manager(
    memory_limit_mb: Optional[int] = None,
    memory_limit_ratio: Optional[float] = None,
    device_id: int = 0,
    logger: Optional[logging.Logger] = None,
) -> GPUMemoryManager:
    """
    获取 GPU 显存管理器单例实例。
    
    Args:
        memory_limit_mb: CUDA 显存阈值 (MB)
        memory_limit_ratio: CUDA 显存使用率阈值 (0.0-1.0)
        device_id: GPU 设备 ID
        logger: 日志记录器
    
    Returns:
        GPUMemoryManager 实例
    """
    global _gpu_memory_manager
    
    if _gpu_memory_manager is None:
        _gpu_memory_manager = GPUMemoryManager(
            memory_limit_mb=memory_limit_mb,
            memory_limit_ratio=memory_limit_ratio,
            device_id=device_id,
            logger=logger,
        )
    
    return _gpu_memory_manager


def get_optimal_device() -> str:
    """
    便捷函数：获取最优推理设备。
    
    Returns:
        设备字符串，如 'cuda:0' 或 'cpu'
    """
    return get_gpu_memory_manager().get_optimal_device()


def should_use_cpu() -> bool:
    """
    便捷函数：检查是否应该使用 CPU 推理。
    
    Returns:
        True 如果应该使用 CPU
    """
    return get_gpu_memory_manager().should_use_cpu()


def get_inference_parameters(use_tensorrt: bool = False, use_sahi: bool = False) -> Dict[str, Any]:
    """
    便捷函数：获取推理参数。
    
    Args:
        use_tensorrt: 是否使用 TensorRT
        use_sahi: 是否使用 SAHI
        
    Returns:
        参数字典
    """
    return get_gpu_memory_manager().get_inference_parameters(use_tensorrt, use_sahi)


def is_degraded() -> bool:
    """
    便捷函数：检查是否处于降级状态。
    
    Returns:
        True 如果处于降级状态
    """
    return get_gpu_memory_manager().is_degraded


def get_current_batch_size() -> int:
    """
    便捷函数：获取当前推荐的 batch 大小。
    
    Returns:
        batch 大小
    """
    return get_gpu_memory_manager().current_batch_size


def get_current_concurrency() -> int:
    """
    便捷函数：获取当前推荐的并发数。
    
    Returns:
        并发数
    """
    return get_gpu_memory_manager().current_concurrency


def force_check_memory() -> Dict[str, Any]:
    """
    便捷函数：强制执行一次显存检查并返回状态。
    
    Returns:
        状态字典
    """
    return get_gpu_memory_manager().force_check()
