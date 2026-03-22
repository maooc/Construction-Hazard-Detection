from __future__ import annotations

import os
import unittest
from unittest.mock import MagicMock
from unittest.mock import patch


class TestMemoryThresholds(unittest.TestCase):
    """Test cases for MemoryThresholds dataclass."""

    def test_from_env_with_no_env_vars(self):
        """Test default values when no environment variables are set."""
        with patch.dict(os.environ, {}, clear=True):
            from src.gpu_memory_manager import MemoryThresholds
            thresholds = MemoryThresholds.from_env()
            self.assertIsNone(thresholds.limit_mb)
            self.assertIsNone(thresholds.limit_ratio)
            self.assertEqual(thresholds.warning_ratio, 0.7)
            self.assertEqual(thresholds.critical_ratio, 0.9)

    def test_from_env_with_limit_mb(self):
        """Test parsing CUDA_MEMORY_LIMIT_MB from environment."""
        with patch.dict(os.environ, {'CUDA_MEMORY_LIMIT_MB': '4096'}):
            from src.gpu_memory_manager import MemoryThresholds
            thresholds = MemoryThresholds.from_env()
            self.assertEqual(thresholds.limit_mb, 4096.0)

    def test_from_env_with_invalid_limit_mb(self):
        """Test handling of invalid CUDA_MEMORY_LIMIT_MB value."""
        with patch.dict(os.environ, {'CUDA_MEMORY_LIMIT_MB': 'invalid'}):
            from src.gpu_memory_manager import MemoryThresholds
            thresholds = MemoryThresholds.from_env()
            self.assertIsNone(thresholds.limit_mb)

    def test_from_env_with_negative_limit_mb(self):
        """Test handling of negative CUDA_MEMORY_LIMIT_MB value."""
        with patch.dict(os.environ, {'CUDA_MEMORY_LIMIT_MB': '-100'}):
            from src.gpu_memory_manager import MemoryThresholds
            thresholds = MemoryThresholds.from_env()
            self.assertIsNone(thresholds.limit_mb)

    def test_from_env_with_limit_ratio(self):
        """Test parsing CUDA_MEMORY_LIMIT_RATIO from environment."""
        with patch.dict(os.environ, {'CUDA_MEMORY_LIMIT_RATIO': '0.8'}):
            from src.gpu_memory_manager import MemoryThresholds
            thresholds = MemoryThresholds.from_env()
            self.assertEqual(thresholds.limit_ratio, 0.8)

    def test_from_env_with_invalid_limit_ratio(self):
        """Test handling of invalid CUDA_MEMORY_LIMIT_RATIO value."""
        with patch.dict(os.environ, {'CUDA_MEMORY_LIMIT_RATIO': 'invalid'}):
            from src.gpu_memory_manager import MemoryThresholds
            thresholds = MemoryThresholds.from_env()
            self.assertIsNone(thresholds.limit_ratio)

    def test_from_env_with_out_of_range_limit_ratio(self):
        """Test handling of out-of-range CUDA_MEMORY_LIMIT_RATIO value."""
        with patch.dict(os.environ, {'CUDA_MEMORY_LIMIT_RATIO': '1.5'}):
            from src.gpu_memory_manager import MemoryThresholds
            thresholds = MemoryThresholds.from_env()
            self.assertIsNone(thresholds.limit_ratio)


class TestGPUMemoryInfo(unittest.TestCase):
    """Test cases for GPUMemoryInfo dataclass."""

    def test_str_representation(self):
        """Test string representation of GPUMemoryInfo."""
        from src.gpu_memory_manager import GPUMemoryInfo
        info = GPUMemoryInfo(
            allocated_mb=1024.0,
            reserved_mb=2048.0,
            total_mb=8192.0,
            free_mb=6144.0,
            usage_ratio=0.125,
        )
        result = str(info)
        self.assertIn('1024.0MB allocated', result)
        self.assertIn('2048.0MB reserved', result)
        self.assertIn('6144.0MB free', result)
        self.assertIn('8192.0MB total', result)
        self.assertIn('12.5% used', result)


class TestGPUMemoryManager(unittest.TestCase):
    """Test cases for GPUMemoryManager class."""

    def setUp(self):
        """Reset singleton state before each test."""
        import src.gpu_memory_manager as gpu_module
        gpu_module.GPUMemoryManager._instance = None
        gpu_module.GPUMemoryManager._initialized = False

    def test_singleton_pattern(self):
        """Test that GPUMemoryManager follows singleton pattern."""
        from src.gpu_memory_manager import GPUMemoryManager
        manager1 = GPUMemoryManager()
        manager2 = GPUMemoryManager()
        self.assertIs(manager1, manager2)

    def test_force_cpu_from_env(self):
        """Test CUDA_FORCE_CPU environment variable."""
        import src.gpu_memory_manager as gpu_module
        from src.gpu_memory_manager import GPUMemoryManager
        from src.gpu_memory_manager import InferenceDevice

        gpu_module.GPUMemoryManager._instance = None
        gpu_module.GPUMemoryManager._initialized = False

        with patch.dict(os.environ, {'CUDA_FORCE_CPU': 'true'}):
            manager = GPUMemoryManager()
            self.assertTrue(manager._force_cpu)
            self.assertEqual(manager.get_inference_device(), InferenceDevice.CPU)

    def test_get_memory_info_no_cuda(self):
        """Test get_memory_info returns None when CUDA is unavailable."""
        from src.gpu_memory_manager import GPUMemoryManager
        import src.gpu_memory_manager as gpu_module

        gpu_module.GPUMemoryManager._instance = None
        gpu_module.GPUMemoryManager._initialized = False

        if not gpu_module.CUDA_AVAILABLE:
            manager = GPUMemoryManager()
            result = manager.get_memory_info()
            self.assertIsNone(result)

    def test_should_fallback_to_cpu_force_cpu(self):
        """Test should_fallback_to_cpu returns True when force_cpu is set."""
        from src.gpu_memory_manager import GPUMemoryManager
        import src.gpu_memory_manager as gpu_module

        gpu_module.GPUMemoryManager._instance = None
        gpu_module.GPUMemoryManager._initialized = False

        with patch.dict(os.environ, {'CUDA_FORCE_CPU': 'true'}):
            manager = GPUMemoryManager()
            self.assertTrue(manager.should_fallback_to_cpu())

    def test_get_torch_device(self):
        """Test get_torch_device returns correct device string."""
        from src.gpu_memory_manager import GPUMemoryManager
        import src.gpu_memory_manager as gpu_module

        gpu_module.GPUMemoryManager._instance = None
        gpu_module.GPUMemoryManager._initialized = False

        with patch.dict(os.environ, {'CUDA_FORCE_CPU': 'true'}):
            manager = GPUMemoryManager()
            self.assertEqual(manager.get_torch_device(), 'cpu')

    def test_get_inference_device_with_frame_count(self):
        """Test get_inference_device respects check interval."""
        from src.gpu_memory_manager import GPUMemoryManager
        from src.gpu_memory_manager import InferenceDevice
        import src.gpu_memory_manager as gpu_module

        gpu_module.GPUMemoryManager._instance = None
        gpu_module.GPUMemoryManager._initialized = False

        with patch.dict(os.environ, {'CUDA_FORCE_CPU': 'false'}):
            manager = GPUMemoryManager()
            if gpu_module.CUDA_AVAILABLE:
                manager._last_check_frame = 0
                manager._current_device = InferenceDevice.GPU

                device = manager.get_inference_device(frame_count=5)
                self.assertEqual(device, InferenceDevice.GPU)
                self.assertEqual(manager._last_check_frame, 0)

                device = manager.get_inference_device(frame_count=15)
                self.assertEqual(device, InferenceDevice.GPU)
                self.assertEqual(manager._last_check_frame, 15)

    def test_try_gpu_operation_with_force_cpu(self):
        """Test try_gpu_operation executes fallback when force_cpu is set."""
        from src.gpu_memory_manager import GPUMemoryManager
        import src.gpu_memory_manager as gpu_module

        gpu_module.GPUMemoryManager._instance = None
        gpu_module.GPUMemoryManager._initialized = False

        with patch.dict(os.environ, {'CUDA_FORCE_CPU': 'true'}):
            manager = GPUMemoryManager()

            def operation():
                return "success"

            def fallback():
                return "fallback"

            result = manager.try_gpu_operation(operation, fallback)
            self.assertEqual(result, "fallback")

    def test_reset_device_preference(self):
        """Test reset_device_preference resets to GPU when CUDA available."""
        from src.gpu_memory_manager import GPUMemoryManager
        from src.gpu_memory_manager import InferenceDevice
        import src.gpu_memory_manager as gpu_module

        gpu_module.GPUMemoryManager._instance = None
        gpu_module.GPUMemoryManager._initialized = False

        with patch.dict(os.environ, {'CUDA_FORCE_CPU': 'false'}):
            manager = GPUMemoryManager()
            if gpu_module.CUDA_AVAILABLE:
                manager._current_device = InferenceDevice.CPU
                manager.reset_device_preference()
                self.assertEqual(manager._current_device, InferenceDevice.GPU)

    def test_properties(self):
        """Test various property accessors."""
        from src.gpu_memory_manager import GPUMemoryManager
        from src.gpu_memory_manager import InferenceDevice
        import src.gpu_memory_manager as gpu_module

        gpu_module.GPUMemoryManager._instance = None
        gpu_module.GPUMemoryManager._initialized = False

        with patch.dict(os.environ, {'CUDA_FORCE_CPU': 'true'}):
            manager = GPUMemoryManager()
            self.assertEqual(manager.current_device, InferenceDevice.CPU)
            self.assertEqual(manager.fallback_count, 0)
            self.assertFalse(manager.is_cuda_available)

    def test_check_memory_status_returns_ok_without_cuda(self):
        """Test check_memory_status returns OK when CUDA unavailable."""
        from src.gpu_memory_manager import GPUMemoryManager
        from src.gpu_memory_manager import MemoryStatus
        import src.gpu_memory_manager as gpu_module

        gpu_module.GPUMemoryManager._instance = None
        gpu_module.GPUMemoryManager._initialized = False

        if not gpu_module.CUDA_AVAILABLE:
            manager = GPUMemoryManager()
            status = manager.check_memory_status()
            self.assertEqual(status, MemoryStatus.OK)


class TestModuleFunctions(unittest.TestCase):
    """Test cases for module-level functions."""

    def setUp(self):
        """Reset singleton state before each test."""
        import src.gpu_memory_manager as gpu_module
        gpu_module.GPUMemoryManager._instance = None
        gpu_module.GPUMemoryManager._initialized = False

    def test_get_gpu_memory_manager(self):
        """Test get_gpu_memory_manager returns singleton."""
        from src.gpu_memory_manager import get_gpu_memory_manager

        manager1 = get_gpu_memory_manager()
        manager2 = get_gpu_memory_manager()
        self.assertIs(manager1, manager2)

    def test_get_inference_device_str(self):
        """Test get_inference_device_str returns correct string."""
        from src.gpu_memory_manager import get_inference_device_str
        import src.gpu_memory_manager as gpu_module

        gpu_module.GPUMemoryManager._instance = None
        gpu_module.GPUMemoryManager._initialized = False

        with patch.dict(os.environ, {'CUDA_FORCE_CPU': 'true'}):
            device_str = get_inference_device_str()
            self.assertEqual(device_str, 'cpu')


class TestEnumsAndDataClasses(unittest.TestCase):
    """Test cases for enums and dataclasses."""

    def test_inference_device_enum_values(self):
        """Test InferenceDevice enum values."""
        from src.gpu_memory_manager import InferenceDevice
        self.assertEqual(InferenceDevice.GPU.value, "cuda")
        self.assertEqual(InferenceDevice.CPU.value, "cpu")
        self.assertEqual(InferenceDevice.AUTO.value, "auto")

    def test_memory_status_enum_values(self):
        """Test MemoryStatus enum values."""
        from src.gpu_memory_manager import MemoryStatus
        self.assertEqual(MemoryStatus.OK.value, "ok")
        self.assertEqual(MemoryStatus.WARNING.value, "warning")
        self.assertEqual(MemoryStatus.CRITICAL.value, "critical")


class TestConcurrencyManagement(unittest.TestCase):
    """Test cases for TensorRT concurrency management."""

    def setUp(self):
        """Reset singleton state before each test."""
        import src.gpu_memory_manager as gpu_module
        gpu_module.GPUMemoryManager._instance = None
        gpu_module.GPUMemoryManager._initialized = False

    def test_default_concurrency_values(self):
        """Test default concurrency configuration."""
        with patch.dict(os.environ, {}, clear=True):
            from src.gpu_memory_manager import MemoryThresholds
            thresholds = MemoryThresholds.from_env()
            self.assertEqual(thresholds.max_concurrency, 4)
            self.assertEqual(thresholds.min_concurrency, 1)
            self.assertEqual(thresholds.concurrency_step, 1)

    def test_concurrency_from_env(self):
        """Test concurrency configuration from environment."""
        env = {
            'CUDA_MAX_CONCURRENCY': '8',
            'CUDA_MIN_CONCURRENCY': '2',
            'CUDA_CONCURRENCY_STEP': '2',
        }
        with patch.dict(os.environ, env):
            from src.gpu_memory_manager import MemoryThresholds
            thresholds = MemoryThresholds.from_env()
            self.assertEqual(thresholds.max_concurrency, 8)
            self.assertEqual(thresholds.min_concurrency, 2)
            self.assertEqual(thresholds.concurrency_step, 2)

    def test_concurrency_properties(self):
        """Test concurrency property accessors."""
        from src.gpu_memory_manager import GPUMemoryManager
        import src.gpu_memory_manager as gpu_module

        gpu_module.GPUMemoryManager._instance = None
        gpu_module.GPUMemoryManager._initialized = False

        with patch.dict(os.environ, {
            'CUDA_MAX_CONCURRENCY': '6',
            'CUDA_MIN_CONCURRENCY': '2',
        }):
            manager = GPUMemoryManager()
            self.assertEqual(manager.max_concurrency, 6)
            self.assertEqual(manager.min_concurrency, 2)
            self.assertEqual(manager.current_concurrency, 6)

    def test_reduce_concurrency(self):
        """Test concurrency reduction logic."""
        from src.gpu_memory_manager import GPUMemoryManager
        import src.gpu_memory_manager as gpu_module

        gpu_module.GPUMemoryManager._instance = None
        gpu_module.GPUMemoryManager._initialized = False

        with patch.dict(os.environ, {
            'CUDA_FORCE_CPU': 'true',
            'CUDA_MAX_CONCURRENCY': '4',
            'CUDA_MIN_CONCURRENCY': '1',
            'CUDA_CONCURRENCY_STEP': '1',
        }):
            manager = GPUMemoryManager()
            manager._current_concurrency = 4
            new_concurrency = manager._reduce_concurrency()
            self.assertEqual(new_concurrency, 3)
            self.assertEqual(manager.current_concurrency, 3)

            manager._reduce_concurrency()
            manager._reduce_concurrency()
            self.assertEqual(manager.current_concurrency, 1)

            manager._reduce_concurrency()
            self.assertEqual(manager.current_concurrency, 1)

    def test_increase_concurrency(self):
        """Test concurrency increase logic."""
        from src.gpu_memory_manager import GPUMemoryManager
        import src.gpu_memory_manager as gpu_module

        gpu_module.GPUMemoryManager._instance = None
        gpu_module.GPUMemoryManager._initialized = False

        with patch.dict(os.environ, {
            'CUDA_FORCE_CPU': 'true',
            'CUDA_MAX_CONCURRENCY': '4',
            'CUDA_MIN_CONCURRENCY': '1',
            'CUDA_CONCURRENCY_STEP': '1',
        }):
            manager = GPUMemoryManager()
            manager._current_concurrency = 2
            new_concurrency = manager._increase_concurrency()
            self.assertEqual(new_concurrency, 3)
            self.assertEqual(manager.current_concurrency, 3)

            manager._increase_concurrency()
            self.assertEqual(manager.current_concurrency, 4)

            manager._increase_concurrency()
            self.assertEqual(manager.current_concurrency, 4)

    def test_reset_concurrency(self):
        """Test concurrency reset."""
        from src.gpu_memory_manager import GPUMemoryManager
        import src.gpu_memory_manager as gpu_module

        gpu_module.GPUMemoryManager._instance = None
        gpu_module.GPUMemoryManager._initialized = False

        with patch.dict(os.environ, {
            'CUDA_FORCE_CPU': 'true',
            'CUDA_MAX_CONCURRENCY': '8',
        }):
            manager = GPUMemoryManager()
            manager._current_concurrency = 2
            manager.reset_concurrency()
            self.assertEqual(manager.current_concurrency, 8)

    def test_get_adaptive_concurrency_without_cuda(self):
        """Test adaptive concurrency returns min when CUDA unavailable."""
        from src.gpu_memory_manager import GPUMemoryManager
        import src.gpu_memory_manager as gpu_module

        gpu_module.GPUMemoryManager._instance = None
        gpu_module.GPUMemoryManager._initialized = False

        with patch.dict(os.environ, {
            'CUDA_FORCE_CPU': 'true',
            'CUDA_MIN_CONCURRENCY': '2',
        }):
            manager = GPUMemoryManager()
            concurrency = manager.get_adaptive_concurrency()
            self.assertEqual(concurrency, 2)

    def test_degradation_strategy_cpu_fallback(self):
        """Test degradation strategy defaults to cpu_fallback."""
        from src.gpu_memory_manager import GPUMemoryManager
        import src.gpu_memory_manager as gpu_module

        gpu_module.GPUMemoryManager._instance = None
        gpu_module.GPUMemoryManager._initialized = False

        with patch.dict(os.environ, {'CUDA_FORCE_CPU': 'true'}):
            manager = GPUMemoryManager()
            strategy = manager.get_degradation_strategy()
            self.assertEqual(strategy, 'cpu_fallback')

    def test_try_gpu_operation_calls_fallback_on_oom(self):
        """Test that try_gpu_operation calls fallback on CUDA OOM."""
        from src.gpu_memory_manager import GPUMemoryManager, InferenceDevice
        import src.gpu_memory_manager as gpu_module

        gpu_module.GPUMemoryManager._instance = None
        gpu_module.GPUMemoryManager._initialized = False

        with patch.dict(os.environ, {'CUDA_FORCE_CPU': 'false'}):
            manager = GPUMemoryManager()
            manager._current_device = InferenceDevice.GPU

            with patch.object(manager, 'should_fallback_to_cpu', return_value=False):
                def gpu_operation():
                    raise RuntimeError("CUDA out of memory")

                fallback_called = []
                def fallback():
                    fallback_called.append(True)
                    return "cpu_result"

                result = manager.try_gpu_operation(gpu_operation, fallback)

                self.assertEqual(result, "cpu_result")
                self.assertTrue(fallback_called)
                self.assertEqual(manager.current_device, InferenceDevice.CPU)
                self.assertEqual(manager.fallback_count, 1)

    def test_try_gpu_operation_uses_cpu_when_force_cpu(self):
        """Test that try_gpu_operation uses fallback when force_cpu is True."""
        from src.gpu_memory_manager import GPUMemoryManager, InferenceDevice
        import src.gpu_memory_manager as gpu_module

        gpu_module.GPUMemoryManager._instance = None
        gpu_module.GPUMemoryManager._initialized = False

        with patch.dict(os.environ, {'CUDA_FORCE_CPU': 'true'}):
            manager = GPUMemoryManager()

            gpu_operation_called = []
            def gpu_operation():
                gpu_operation_called.append(True)
                return "gpu_result"

            fallback_called = []
            def fallback():
                fallback_called.append(True)
                return "cpu_result"

            result = manager.try_gpu_operation(gpu_operation, fallback)

            self.assertEqual(result, "cpu_result")
            self.assertTrue(fallback_called)
            self.assertFalse(gpu_operation_called)
            self.assertEqual(manager.current_device, InferenceDevice.CPU)

    def test_get_torch_device_returns_correct_string(self):
        """Test that get_torch_device returns correct device string."""
        from src.gpu_memory_manager import GPUMemoryManager, InferenceDevice
        import src.gpu_memory_manager as gpu_module

        gpu_module.GPUMemoryManager._instance = None
        gpu_module.GPUMemoryManager._initialized = False

        with patch.dict(os.environ, {'CUDA_FORCE_CPU': 'true'}):
            manager = GPUMemoryManager()
            self.assertEqual(manager.get_torch_device(), 'cpu')

        gpu_module.GPUMemoryManager._instance = None
        gpu_module.GPUMemoryManager._initialized = False

        with patch.dict(os.environ, {'CUDA_FORCE_CPU': 'false'}):
            manager = GPUMemoryManager()
            if gpu_module.CUDA_AVAILABLE:
                manager._current_device = InferenceDevice.GPU
                self.assertEqual(manager.get_torch_device(), 'cuda')


if __name__ == '__main__':
    unittest.main()
