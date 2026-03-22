from __future__ import annotations

import asyncio
import gc
import logging
import time
from typing import Any
from typing import Callable

import cv2
import numpy as np
from sahi.predict import get_sliced_prediction

from examples.YOLO_server_api.backend.config import USE_SAHI
from examples.YOLO_server_api.backend.config import USE_TENSORRT
from examples.YOLO_server_api.backend.config import ENABLE_GPU_MEMORY_ADAPTIVE
from examples.YOLO_server_api.backend.config import CUDA_MEMORY_LIMIT_MB
from examples.YOLO_server_api.backend.config import CUDA_MEMORY_LIMIT_RATIO
from examples.YOLO_server_api.backend.config import GPU_DEVICE_ID
from examples.YOLO_server_api.backend.config import MAX_BATCH_SIZE
from examples.YOLO_server_api.backend.config import MAX_CONCURRENCY
from src.gpu_memory_manager import get_gpu_memory_manager
from src.gpu_memory_manager import should_use_cpu
from src.gpu_memory_manager import get_inference_parameters
from src.gpu_memory_manager import get_current_batch_size
from src.gpu_memory_manager import get_current_concurrency
from src.gpu_memory_manager import is_degraded


def convert_to_image(data: bytes) -> np.ndarray:
    """Convert raw bytes data to OpenCV BGR image array.

    Args:
        data: Raw image bytes data to be decoded.

    Returns:
        Decoded image as OpenCV BGR numpy array.

    Raises:
        cv2.error: If the image data cannot be decoded.
    """
    # Convert bytes to numpy array for image decoding
    npimg = np.frombuffer(data, np.uint8)
    return cv2.imdecode(npimg, cv2.IMREAD_COLOR)


# 初始化日志记录器
_logger = logging.getLogger(__name__)

# 初始化 GPU 显存管理器
_gpu_manager = get_gpu_memory_manager(
    memory_limit_mb=CUDA_MEMORY_LIMIT_MB,
    memory_limit_ratio=CUDA_MEMORY_LIMIT_RATIO,
    device_id=GPU_DEVICE_ID,
    logger=_logger,
) if ENABLE_GPU_MEMORY_ADAPTIVE else None

# 配置 GPU 管理器的 batch 和并发限制
if _gpu_manager is not None:
    _gpu_manager.max_batch_size = MAX_BATCH_SIZE
    _gpu_manager.max_concurrency = MAX_CONCURRENCY


def _get_inference_semaphore() -> asyncio.Semaphore:
    """
    根据当前显存状态获取合适的并发信号量。
    
    Returns:
        配置了适当并发数的信号量
    """
    if _gpu_manager is not None and ENABLE_GPU_MEMORY_ADAPTIVE:
        current_concurrency = get_current_concurrency()
        return asyncio.Semaphore(current_concurrency)
    return asyncio.Semaphore(MAX_CONCURRENCY)


# 全局并发信号量
INFERENCE_SEMAPHORE = _get_inference_semaphore()


async def _update_semaphore_if_needed() -> None:
    """
    根据显存状态动态更新信号量的并发数。
    """
    global INFERENCE_SEMAPHORE
    if _gpu_manager is not None and ENABLE_GPU_MEMORY_ADAPTIVE:
        current_concurrency = get_current_concurrency()
        if INFERENCE_SEMAPHORE._value != current_concurrency:
            _logger.debug(
                f"更新推理并发数: {INFERENCE_SEMAPHORE._value} -> {current_concurrency}"
            )
            INFERENCE_SEMAPHORE = asyncio.Semaphore(current_concurrency)


async def get_prediction_result(img: np.ndarray, model: Any) -> Any:
    """
    Generate prediction results using TensorRT, SAHI, or standard YOLO
    inference with GPU memory adaptive switching.

    Args:
        img: Input image as numpy array in BGR format.
        model: Loaded YOLO model (either Ultralytics or SAHI compatible).

    Returns:
        Prediction results from the model. Format varies based on inference
        method:
        - TensorRT: Ultralytics Results object
        - SAHI: SlicedPrediction object with object_prediction_list
        - Standard: Ultralytics Results object

    Raises:
        cv2.error: If the image cannot be processed or model inference fails.

    Note:
        This function is designed to be wrapped with asyncio.to_thread for
        non-blocking execution in async contexts.
    """
    # 获取推理参数（考虑显存状态和推理后端类型）
    inference_params = {}
    use_cpu_inference = False
    original_device = None
    device_override = None
    
    if _gpu_manager is not None and ENABLE_GPU_MEMORY_ADAPTIVE:
        # 获取针对当前后端的推理参数
        inference_params = get_inference_parameters(
            use_tensorrt=USE_TENSORRT,
            use_sahi=USE_SAHI
        )
        
        device_override = inference_params.get('device')
        is_degraded = inference_params.get('is_degraded', False)
        degradation_reason = inference_params.get('degradation_reason')
        
        if is_degraded and degradation_reason:
            if degradation_reason == 'memory_exceeded_tensorrt_fallback':
                _logger.warning(
                    f"[TensorRT 降级] 显存不足，使用限制配置: "
                    f"batch={inference_params.get('batch_size')}, "
                    f"concurrency={inference_params.get('concurrency')}"
                )
            elif degradation_reason == 'memory_exceeded_cpu_fallback':
                use_cpu_inference = True
                _logger.info("GPU 显存不足，临时切换到 CPU 推理")
                # 保存原始设备并将模型移到 CPU
                if hasattr(model, 'device'):
                    original_device = model.device
                    model.to('cpu')
    
    try:
        # SAHI sliced inference path for better small object detection
        if USE_SAHI:
            # SAHI 特殊处理：调整 slice 大小以适应显存限制
            slice_height, slice_width = _get_sahi_slice_size()
            return get_sliced_prediction(
                img,
                model,
                slice_height=slice_height,
                slice_width=slice_width,
                overlap_height_ratio=0.3,
                overlap_width_ratio=0.3,
            )
        else:  # Ultralytics (TensorRT or standard) inference path
            # Ultralytics returns list[Results], we only need the first result
            # for single image
            return model.predict(source=img, verbose=False)[0]
    finally:
        # 如果模型被移到 CPU，尝试移回 GPU
        if use_cpu_inference and original_device is not None:
            try:
                model.to(original_device)
                _logger.debug(f"模型已移回原始设备: {original_device}")
            except Exception as e:
                _logger.warning(f"将模型移回原始设备失败: {e}")


def _get_sahi_slice_size() -> tuple[int, int]:
    """
    根据显存状态获取合适的 SAHI 切片大小。
    
    Returns:
        (slice_height, slice_width)
    """
    if _gpu_manager is None or not ENABLE_GPU_MEMORY_ADAPTIVE:
        return (370, 370)
    
    # 根据降级级别调整切片大小
    degradation_level = _gpu_manager.degradation_level
    if degradation_level >= 2:
        # 严重降级：使用更小的切片
        return (256, 256)
    elif degradation_level >= 1:
        # 轻度降级：使用中等切片
        return (320, 320)
    else:
        # 正常：使用默认切片
        return (370, 370)


def compile_detection_data(result: Any) -> list[list[float | int]]:
    """
    Standardise detection results from SAHI and Ultralytics
    into uniform format.

    Args:
        result:
            Detection result object from either SAHI or Ultralytics inference.

    Returns:
        List of detections in format [x1, y1, x2, y2, confidence, label_id].

    Note:
        - SAHI results have 'object_prediction_list' attribute
        - Ultralytics results have 'boxes' attribute
    """
    datas: list[list[float | int]] = []

    # Handle SAHI prediction results (EAFP)
    try:
        opl = result.object_prediction_list  # may raise AttributeError
        for obj in opl:
            label = int(obj.category.id)
            x1, y1, x2, y2 = (int(x) for x in obj.bbox.to_voc_bbox())
            conf = float(obj.score.value)
            datas.append([x1, y1, x2, y2, conf, label])
        return datas
    except AttributeError:
        pass

    # Handle Ultralytics prediction results
    boxes = result.boxes
    for i in range(len(boxes)):
        x1, y1, x2, y2 = map(int, boxes.xyxy[i].tolist())
        conf = float(boxes.conf[i].item())
        label = int(boxes.cls[i].item())
        datas.append([x1, y1, x2, y2, conf, label])
    return datas


async def process_labels(
    datas: list[list[float | int]],
) -> list[list[float | int]]:
    """
    Process detection labels by removing overlapping and contained detections.

    Applies a multi-stage filtering process to clean up detection results:
    1. Remove overlapping labels (e.g., hardhat vs no_hardhat conflicts)
    2. Remove completely contained labels (nested detections)
    3. Re-run overlap removal to catch any new conflicts

    Args:
        datas: List of detection data in format [x1, y1, x2, y2, conf, label].

    Returns:
        Cleaned detection data with conflicts resolved.

    Note:
        The double overlap removal ensures that removing contained labels
        doesn't create new overlapping conflicts.
    """
    # First pass: remove overlapping detections
    datas = await remove_overlapping_labels(datas)
    # Remove completely contained detections
    datas = await remove_completely_contained_labels(datas)
    # Final pass: clean up any remaining overlaps
    datas = await remove_overlapping_labels(datas)
    return datas


# Global semaphore for controlling concurrency in inference
INFERENCE_SEMAPHORE: asyncio.Semaphore = asyncio.Semaphore(4)


async def run_detection_from_bytes(
    img_bytes: bytes,
    model_instance: Any,
    semaphore: asyncio.Semaphore | None = None,
) -> tuple[list[list[float | int]], dict[str, float]]:
    """
    Run detection on image bytes with concurrency control.

    Args:
        img_bytes: The raw image bytes.
        model_instance: The loaded model instance.
        semaphore:
            The concurrency limit (optional).
            If not provided, use INFERENCE_SEMAPHORE.

        Returns:
                A tuple containing:
                - A list of detection results in the format
                    [x1, y1, x2, y2, conf, label].
                - A dictionary with timing information for 'inference'
                    and 'post' processing.
    """
    img = convert_to_image(img_bytes)

    # Concurrency limit: use HTTP's limit by default, WS can pass its own
    sem = semaphore or INFERENCE_SEMAPHORE

    inference_start = time.time()
    async with sem:
        result = await get_prediction_result(img, model_instance)
    inference_time = time.time() - inference_start

    post_start = time.time()
    datas = compile_detection_data(result)
    datas = await process_labels(datas)
    post_time = time.time() - post_start

    return datas, {'inference': inference_time, 'post': post_time}


def get_category_indices(
    datas: list[list[float | int]],
) -> dict[str, list[int]]:
    """Generate category indices for safety equipment detection filtering.

    Creates index mappings for different safety equipment categories to enable
    efficient conflict resolution between positive and negative detections.

    Args:
        datas: List of detection data in format [x1, y1, x2, y2, conf, label].

    Returns:
        Dictionary mapping category names to lists of detection indices:
        - 'hardhat': Indices of hard hat detections (label 0)
        - 'no_hardhat': Indices of no hard hat detections (label 2)
        - 'safety_vest': Indices of safety vest detections (label 7)
        - 'no_safety_vest': Indices of no safety vest detections (label 4)

    Note:
        Label IDs are based on the trained model's class definitions.
    """
    return {
        'hardhat': [i for i, d in enumerate(datas) if d[5] == 0],
        'no_hardhat': [i for i, d in enumerate(datas) if d[5] == 2],
        'safety_vest': [i for i, d in enumerate(datas) if d[5] == 7],
        'no_safety_vest': [i for i, d in enumerate(datas) if d[5] == 4],
    }


async def _calc_and_filter(
    idxs1: list[int],
    idxs2: list[int],
    datas: list[list[float | int]],
    fn: Callable,
) -> set[int]:
    """Apply filtering function to calculate conflicting detection indices.

    Helper function that applies a conflict detection function between two sets
    of detection indices and accumulates the results.

    Args:
        idxs1: Indices of the first detection category.
        idxs2: Indices of the second detection category.
        datas: Complete detection data list.
        fn: Filtering function to apply (e.g., find_overlaps, find_contained).

    Returns:
        Set of detection indices that should be removed due to conflicts.

    Note:
        This function enables efficient batch processing of conflict detection
        between different category pairs.
    """
    bad: set[int] = set()
    for idx1 in idxs1:
        bad |= await fn(idx1, idxs2, datas)
    return bad


async def remove_overlapping_labels(
    datas: list[list[float | int]],
) -> list[list[float | int]]:
    """
    Remove overlapping detections
    between conflicting safety equipment categories.

    Args:
        datas: List of detection data in format [x1, y1, x2, y2, conf, label].

    Returns:
        Filtered detection data with overlapping conflicts removed.

    Note:
        Uses intersection over union (IoU) threshold to determine overlaps.
        Memory cleanup with gc.collect() is performed after removal operations.
    """
    ci = get_category_indices(datas)
    bad = set()

    # Find overlaps between hardhat and no_hardhat detections
    bad |= await _calc_and_filter(
        ci['hardhat'], ci['no_hardhat'], datas, find_overlaps,
    )
    # Find overlaps between safety_vest and no_safety_vest detections
    bad |= await _calc_and_filter(
        ci['safety_vest'], ci['no_safety_vest'], datas, find_overlaps,
    )

    # Remove conflicting detections in reverse order to maintain indices
    for i in sorted(bad, reverse=True):
        datas.pop(i)

    # Force garbage collection to free memory from removed detections
    gc.collect()
    return datas


async def find_overlaps(
    i1: int,
    idxs2: list[int],
    datas: list[list[float | int]],
    thr: float = 0.5,
) -> set[int]:
    """Find detections that overlap with a reference detection above threshold.

    Compares a reference detection against a list of candidate detections to
    identify those with overlap ratios exceeding the specified threshold.

    Args:
        i1: Index of the reference detection.
        idxs2: List of candidate detection indices to compare against.
        datas: Complete detection data list.
        thr: Overlap ratio threshold (default 0.5, meaning 50% overlap).

    Returns:
        Set of detection indices that overlap significantly with the reference.

    Note:
        Uses intersection over union (IoU) calculation
            for overlap determination.
    """
    return {
        i2
        for i2 in idxs2
        if overlap_ratio(datas[i1][:4], datas[i2][:4]) > thr
    }


def overlap_ratio(
    b1: list[float | int],
    b2: list[float | int],
) -> float:
    """
    Calculate intersection over union (IoU) ratio between two bounding boxes.

    Args:
        b1: First bounding box as [x1, y1, x2, y2].
        b2: Second bounding box as [x1, y1, x2, y2].

    Returns:
        IoU ratio as float between 0.0 (no overlap) and 1.0 (complete overlap).

    Note:
        Uses the intersection area divided by union area formula.
        Handles edge cases where boxes don't overlap (returns 0.0).
    """
    # Calculate intersection boundaries
    x1, y1, x2, y2 = (
        max(b1[0], b2[0]),  # Left edge of intersection
        max(b1[1], b2[1]),  # Top edge of intersection
        min(b1[2], b2[2]),  # Right edge of intersection
        min(b1[3], b2[3]),  # Bottom edge of intersection
    )

    # Calculate intersection area
    inter = area(x1, y1, x2, y2)

    # Calculate union area (area of both boxes minus intersection)
    union_area = area(*b1) + area(*b2) - inter

    # Return IoU ratio (handle division by zero)
    return inter / float(union_area) if union_area > 0 else 0.0


def area(
    x1: float | int, y1: float | int,
    x2: float | int, y2: float | int,
) -> int:
    """Calculate the area of a bounding box defined by corner coordinates.

    Computes the area of a rectangular bounding box, handling edge cases where
    the coordinates may result in invalid (negative) dimensions.

    Args:
        x1: Left coordinate of the bounding box.
        y1: Top coordinate of the bounding box.
        x2: Right coordinate of the bounding box.
        y2: Bottom coordinate of the bounding box.

    Returns:
        Area as integer. Returns 0 for invalid bounding boxes.

    Note:
        Uses max(0, dimension + 1) to handle pixel-perfect area calculation
        and prevent negative areas from invalid coordinates.
    """
    # Calculate width and height, ensuring non-negative values
    width = max(0, x2 - x1 + 1)
    height = max(0, y2 - y1 + 1)
    # Ensure the return type is explicitly an integer
    return int(width * height)


async def remove_completely_contained_labels(
    datas: list[list[float | int]],
) -> list[list[float | int]]:
    """
    Remove detections that are completely contained within other detections.

    Args:
        datas: List of detection data in format [x1, y1, x2, y2, conf, label].

    Returns:
        Filtered detection data with contained detections removed.

    Note:
        Processes conflicting categories (hardhat vs no_hardhat, safety_vest vs
        no_safety_vest) to resolve containment conflicts between positive and
        negative detections.
    """
    ci = get_category_indices(datas)
    bad = set()

    # Find contained detections between hardhat and no_hardhat categories
    bad |= await _calc_and_filter(
        ci['hardhat'], ci['no_hardhat'], datas, find_contained,
    )
    # Find contained detections between safety_vest
    # and no_safety_vest categories
    bad |= await _calc_and_filter(
        ci['safety_vest'], ci['no_safety_vest'], datas, find_contained,
    )

    # Remove contained detections in reverse order to maintain indices
    for i in sorted(bad, reverse=True):
        datas.pop(i)
    return datas


async def find_contained(
    i1: int,
    idxs2: list[int],
    datas: list[list[float | int]],
) -> set[int]:
    """
    Find detections that have containment relationships
    with a reference detection.

    Args:
        i1: Index of the reference detection.
        idxs2: List of candidate detection indices to compare against.
        datas: Complete detection data list.

    Returns:
        Set of detection indices that have containment relationships (either
        direction) with the reference detection.

    Note:
        Checks both directions: reference contained in candidate, and candidate
        contained in reference, to identify all containment conflicts.
    """
    res = set()
    for i2 in idxs2:
        # Check if candidate detection is contained within reference
        if contained(datas[i2][:4], datas[i1][:4]):
            res.add(i2)
        # Check if reference detection is contained within candidate
        elif contained(datas[i1][:4], datas[i2][:4]):
            res.add(i1)
    return res


def contained(
    inner: list[float | int],
    outer: list[float | int],
) -> bool:
    """Check if one bounding box is completely contained within another.

    Determines whether the inner bounding box is entirely enclosed by the outer
    bounding box by comparing all four corner coordinates.

    Args:
        inner: Inner bounding box as [x1, y1, x2, y2].
        outer: Outer bounding box as [x1, y1, x2, y2].

    Returns:
        True if inner box is completely contained within outer box,
            False otherwise.

    Note:
        Uses inclusive comparison (<=, >=) to handle edge cases where boxes
        share boundary coordinates.
    """
    return (
        inner[0] >= outer[0]  # Inner left >= outer left
        and inner[1] >= outer[1]  # Inner top >= outer top
        and inner[2] <= outer[2]  # Inner right <= outer right
        and inner[3] <= outer[3]  # Inner bottom <= outer bottom
    )
