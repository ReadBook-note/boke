# boundary_utils_configurable.py
# -*- coding: utf-8 -*-


import glob
import json
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

# -----------------------------
# NumPy >= 1.24 兼容旧别名
# -----------------------------
for alias, actual in {
    "bool": bool,
    "int": int,
    "float": float,
    "complex": complex,
    "object": object,
}.items():
    if not hasattr(np, alias):
        setattr(np, alias, actual)

import tensorflow as tf
from tensorflow.keras.layers import LSTM, GRU, SimpleRNN, Bidirectional


DATASET_ALIASES = {
    "mnist": "mnist",
    "fashion": "fashion_mnist",
    "fashion-mnist": "fashion_mnist",
    "fashion_mnist": "fashion_mnist",
    "fmnist": "fashion_mnist",
    "ecg": "ecg5000",
    "ecg5000": "ecg5000",
    "custom": "custom_npz",
    "custom_npz": "custom_npz",
}

RNN_TYPE_ALIASES = {
    "lstm": "lstm",
    "gru": "gru",
    "rnn": "simple_rnn",
    "simple_rnn": "simple_rnn",
    "simplernn": "simple_rnn",
}

RNN_LAYER_CLASSES = {
    "lstm": LSTM,
    "gru": GRU,
    "simple_rnn": SimpleRNN,
}


# =========================================================
# 一、名称规范化
# =========================================================

def canonical_dataset_name(name: str) -> str:
    if name is None:
        raise ValueError("dataset 不能为空")
    key = str(name).lower().strip()
    if key not in DATASET_ALIASES:
        raise ValueError(
            f"未知 dataset={name}. "
            f"可选: {sorted(set(DATASET_ALIASES.values()))}"
        )
    return DATASET_ALIASES[key]


def canonical_rnn_type(name: str) -> str:
    if name is None:
        raise ValueError("rnn_type 不能为空")
    key = str(name).lower().strip()
    if key not in RNN_TYPE_ALIASES:
        raise ValueError(
            f"未知 rnn_type={name}. "
            f"可选: {sorted(set(RNN_TYPE_ALIASES.values()))}"
        )
    return RNN_TYPE_ALIASES[key]


def default_rnn_layer_name(rnn_type: str) -> str:
    rnn_type = canonical_rnn_type(rnn_type)
    return f"{rnn_type}_feature"


# =========================================================
# 二、文件搜索与加载
# =========================================================

def _as_path(path_like: Union[str, Path]) -> Path:
    return Path(path_like).expanduser().resolve()


def _latest_file(files: Sequence[Union[str, Path]]) -> Path:
    files = [Path(f) for f in files]
    if not files:
        raise FileNotFoundError("候选文件列表为空")
    return max(files, key=lambda p: p.stat().st_mtime)


def _glob_paths(directory: Union[str, Path], patterns: Sequence[str]) -> List[Path]:

    directory = Path(directory)
    paths: List[Path] = []

    for pattern in patterns:
        # 旧结构：只搜根目录
        paths.extend(Path(p) for p in glob.glob(str(directory / pattern)))

        # 新结构：递归搜索子目录
        paths.extend(Path(p) for p in glob.glob(str(directory / "**" / pattern), recursive=True))

    # 去重并保持稳定顺序
    unique = []
    seen = set()
    for p in paths:
        rp = str(p.resolve())
        if rp not in seen and p.exists():
            unique.append(p)
            seen.add(rp)
    return unique


def _npz_has_keys(path: Path, required_keys: Iterable[str]) -> bool:
    try:
        with np.load(path, allow_pickle=True) as data:
            return all(k in data for k in required_keys)
    except Exception:
        return False


def load_latest_model(
    dataset: str = "mnist",
    rnn_type: str = "lstm",
    model_dir: Union[str, Path] = "generated_boundaries",
    model_path: Optional[Union[str, Path]] = None,
    compile_model: bool = True,
) -> tf.keras.Model:

    dataset = canonical_dataset_name(dataset)
    rnn_type = canonical_rnn_type(rnn_type)

    if model_path is not None:
        path = _as_path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"指定的模型文件不存在: {path}")
        print(f"✅ 加载指定模型: {path}")
        return tf.keras.models.load_model(path, compile=compile_model)

    model_dir = Path(model_dir)
    patterns = [
        f"trained_{dataset}_{rnn_type}_model_*.h5",
        f"trained_{dataset}_{rnn_type}_model_*.keras",
        f"*{dataset}*{rnn_type}*model*.h5",
        f"*{dataset}*{rnn_type}*model*.keras",
    ]

    # 兼容你原始的 MNIST + LSTM 模型命名
    if dataset == "mnist" and rnn_type == "lstm":
        patterns.append("trained_lstm_model_*.h5")

    files = _glob_paths(model_dir, patterns)
    if not files:
        raise FileNotFoundError(
            f"❌ 未找到模型文件。搜索目录: {model_dir}, "
            f"dataset={dataset}, rnn_type={rnn_type}, patterns={patterns}"
        )

    latest = _latest_file(files)
    print(f"✅ 加载最新模型: {latest}")
    return tf.keras.models.load_model(latest, compile=compile_model)


def load_latest_config(
    dataset: str = "mnist",
    rnn_type: str = "lstm",
    config_dir: Union[str, Path] = "generated_boundaries",
) -> Optional[Dict]:

    dataset = canonical_dataset_name(dataset)
    rnn_type = canonical_rnn_type(rnn_type)
    config_dir = Path(config_dir)

    patterns = [
        f"config_{dataset}_{rnn_type}_*.json",
        f"*{dataset}*{rnn_type}*config*.json",
    ]
    files = _glob_paths(config_dir, patterns)
    if not files:
        return None

    latest = _latest_file(files)
    with open(latest, "r", encoding="utf-8") as f:
        config = json.load(f)
    config["_config_path"] = str(latest)
    return config


def load_latest_boundary(
    dataset: str = "mnist",
    rnn_type: str = "lstm",
    boundary_dir: Union[str, Path] = "generated_boundaries",
    boundary_path: Optional[Union[str, Path]] = None,
    required_keys: Sequence[str] = ("boundary",),
):

    dataset = canonical_dataset_name(dataset)
    rnn_type = canonical_rnn_type(rnn_type)

    if boundary_path is not None:
        path = _as_path(boundary_path)
        if not path.exists():
            raise FileNotFoundError(f"指定的边界文件不存在: {path}")
        if not _npz_has_keys(path, required_keys):
            raise KeyError(f"边界文件 {path} 缺少必要键: {list(required_keys)}")
        print(f"✅ 加载指定边界文件: {path}")
        return np.load(path, allow_pickle=True)

    boundary_dir = Path(boundary_dir)
    patterns = [
        f"boundaries_{dataset}_{rnn_type}_*.npz",
        f"boundary_{dataset}_{rnn_type}_*.npz",
        f"*boundaries*{dataset}*{rnn_type}*.npz",
        f"*boundary*{dataset}*{rnn_type}*.npz",
    ]

    # 兼容旧实验：旧文件可能没有 dataset/rnn_type 前缀
    if dataset == "mnist" and rnn_type == "lstm":
        patterns.append("*.npz")

    candidates = _glob_paths(boundary_dir, patterns)

    # 排除明显不是边界文件的 npz
    exclude_keywords = [
        "selected_seed",
        "selected_seeds",
        "seed_",
        "seeds_",
        "fuzz",
        "fuzzed",
        "history",
        "metrics",
        "result",
    ]
    filtered = []
    for p in candidates:
        name = p.name.lower()
        if any(k in name for k in exclude_keywords):
            continue
        if _npz_has_keys(p, required_keys):
            filtered.append(p)

    if not filtered:
        raise FileNotFoundError(
            f"❌ 未找到有效边界文件。搜索目录: {boundary_dir}, "
            f"dataset={dataset}, rnn_type={rnn_type}, required_keys={list(required_keys)}"
        )

    latest = _latest_file(filtered)
    print(f"✅ 加载最新边界文件: {latest}")
    return np.load(latest, allow_pickle=True)


def load_prepared_data(
    dataset: str = "mnist",
    prepared_data_dir: Union[str, Path] = "prepared_data",
    split: str = "test",
) -> Tuple[np.ndarray, np.ndarray]:

    dataset = canonical_dataset_name(dataset)
    split = split.lower().strip()
    if split not in {"train", "test"}:
        raise ValueError("split 只能是 train 或 test")

    base = Path(prepared_data_dir) / dataset
    x_path = base / f"{dataset}_{split}_images.npy"
    y_path = base / f"{dataset}_{split}_labels.npy"

    if not x_path.exists() or not y_path.exists():
        raise FileNotFoundError(
            f"找不到预处理数据: {x_path} / {y_path}. "
            "请先运行 train_model_configurable.py，并确保 --export_prepared_data True。"
        )

    x = np.load(x_path).astype(np.float32)
    y = np.load(y_path).astype(np.int64)
    return x, y


# =========================================================
# 三、RNN 层定位与隐藏状态提取
# =========================================================

def _is_rnn_layer(layer, rnn_type: Optional[str] = None) -> bool:

    if rnn_type is None:
        rnn_classes = tuple(RNN_LAYER_CLASSES.values())
        if isinstance(layer, rnn_classes):
            return True
        if isinstance(layer, Bidirectional):
            return isinstance(layer.layer, rnn_classes)
        return False

    rnn_type = canonical_rnn_type(rnn_type)
    cls = RNN_LAYER_CLASSES[rnn_type]

    if isinstance(layer, cls):
        return True

    if isinstance(layer, Bidirectional) and isinstance(layer.layer, cls):
        return True

    return False


def get_rnn_layer(
    model: tf.keras.Model,
    rnn_type: Optional[str] = None,
    rnn_layer_name: Optional[str] = None,
):

    if rnn_layer_name:
        try:
            layer = model.get_layer(rnn_layer_name)
            print(f"✅ 使用指定 RNN 层: {layer.name}")
            return layer
        except ValueError as e:
            available = [layer.name for layer in model.layers]
            raise ValueError(
                f"找不到指定 RNN 层: {rnn_layer_name}. "
                f"当前模型层: {available}"
            ) from e

    canonical_type = canonical_rnn_type(rnn_type) if rnn_type is not None else None

    # 优先找 train_model_configurable.py 生成的标准层名
    if canonical_type is not None:
        expected_name = default_rnn_layer_name(canonical_type)
        try:
            layer = model.get_layer(expected_name)
            print(f"✅ 使用默认 RNN 层名: {layer.name}")
            return layer
        except ValueError:
            pass

    # 根据类型查找
    typed_matches = [
        layer for layer in model.layers
        if _is_rnn_layer(layer, canonical_type)
    ]
    if typed_matches:
        layer = typed_matches[0]
        print(f"✅ 根据层类型定位 RNN 层: {layer.name}")
        return layer

    # 未指定类型时，查找任意 RNN 层
    if canonical_type is None:
        any_matches = [layer for layer in model.layers if _is_rnn_layer(layer, None)]
        if any_matches:
            layer = any_matches[0]
            print(f"✅ 自动定位 RNN 层: {layer.name}")
            return layer

    # 根据层名兜底查找
    name_keywords = []
    if canonical_type == "lstm":
        name_keywords = ["lstm"]
    elif canonical_type == "gru":
        name_keywords = ["gru"]
    elif canonical_type == "simple_rnn":
        name_keywords = ["simple_rnn", "simplernn", "rnn"]
    else:
        name_keywords = ["lstm", "gru", "simple_rnn", "simplernn", "rnn"]

    name_matches = [
        layer for layer in model.layers
        if any(k in layer.name.lower() for k in name_keywords)
    ]
    if name_matches:
        layer = name_matches[0]
        print(f"⚠️ 根据层名兜底定位 RNN 层: {layer.name}")
        return layer

    available = [(layer.name, layer.__class__.__name__) for layer in model.layers]
    raise ValueError(
        "❌ 未能在模型中定位 RNN 层。"
        f" rnn_type={rnn_type}, rnn_layer_name={rnn_layer_name}, 当前模型层={available}"
    )


def get_hidden_extractor(
    model: tf.keras.Model,
    rnn_type: Optional[str] = None,
    rnn_layer_name: Optional[str] = None,
) -> tf.keras.Model:

    rnn_layer = get_rnn_layer(
        model=model,
        rnn_type=rnn_type,
        rnn_layer_name=rnn_layer_name,
    )

    extractor = tf.keras.Model(
        inputs=model.input,
        outputs=rnn_layer.output,
        name=f"hidden_extractor_{rnn_layer.name}",
    )

    return extractor


def _to_last_hidden(h: np.ndarray) -> np.ndarray:

    h = np.asarray(h)
    if h.ndim == 2:
        return h
    if h.ndim == 3:
        return h[:, -1, :]
    raise ValueError(f"隐藏状态输出维度异常: {h.shape}")


def extract_hidden_states(
    model: tf.keras.Model,
    x_batch: np.ndarray,
    rnn_type: Optional[str] = None,
    rnn_layer_name: Optional[str] = None,
    batch_size: int = 256,
    verbose: int = 0,
) -> np.ndarray:

    x_batch = np.asarray(x_batch, dtype=np.float32)
    extractor = get_hidden_extractor(
        model=model,
        rnn_type=rnn_type,
        rnn_layer_name=rnn_layer_name,
    )
    h = extractor.predict(x_batch, batch_size=batch_size, verbose=verbose)
    return _to_last_hidden(h).astype(np.float32)


def hidden_forward_tensor(
    model: tf.keras.Model,
    x_tensor: tf.Tensor,
    rnn_type: Optional[str] = None,
    rnn_layer_name: Optional[str] = None,
) -> tf.Tensor:

    extractor = get_hidden_extractor(
        model=model,
        rnn_type=rnn_type,
        rnn_layer_name=rnn_layer_name,
    )
    h = extractor(x_tensor)
    if len(h.shape) == 3:
        h = h[:, -1, :]
    return h


# =========================================================
# 四、距离、Prox、Hdiv 等指标
# =========================================================

def hidden_distance_matrix(H_x: np.ndarray, H_boundary: np.ndarray) -> np.ndarray:

    H_x = np.asarray(H_x, dtype=np.float32)
    H_boundary = np.asarray(H_boundary, dtype=np.float32)

    if H_x.ndim != 2 or H_boundary.ndim != 2:
        raise ValueError(
            f"H_x 和 H_boundary 必须是二维矩阵，当前: {H_x.shape}, {H_boundary.shape}"
        )

    return np.linalg.norm(
        H_x[:, None, :] - H_boundary[None, :, :],
        axis=2,
    )


def hidden_distance_to_boundary(H_x: np.ndarray, H_boundary: np.ndarray) -> np.ndarray:

    dist = hidden_distance_matrix(H_x, H_boundary)
    return dist.min(axis=1)


def nearest_boundary_regions(H_x: np.ndarray, H_boundary: np.ndarray) -> np.ndarray:
    """
    返回每个样本最近的边界实例编号。
    """
    dist = hidden_distance_matrix(H_x, H_boundary)
    return dist.argmin(axis=1)


def compute_entropy_from_regions(
    selected_regions: np.ndarray,
    num_regions: int,
    normalize: bool = True,
) -> float:

    selected_regions = np.asarray(selected_regions, dtype=np.int64).reshape(-1)
    if selected_regions.size == 0 or num_regions <= 0:
        return 0.0

    counts = np.bincount(selected_regions, minlength=num_regions).astype(np.float64)
    total = counts.sum()
    if total <= 0:
        return 0.0

    probs = counts / total
    probs = probs[probs > 0]
    entropy = -np.sum(probs * np.log(probs + 1e-12))

    if normalize and num_regions > 1:
        entropy = entropy / np.log(num_regions)

    return float(entropy)


def compute_proximity(min_dist: np.ndarray, eps: float = 1e-8) -> float:

    min_dist = np.asarray(min_dist, dtype=np.float64).reshape(-1)
    if min_dist.size == 0:
        return 0.0
    return float(1.0 / (np.mean(min_dist) + eps))


def compute_boundary_metrics(
    H_x: np.ndarray,
    H_boundary: np.ndarray,
    normalize_entropy: bool = True,
    eps: float = 1e-8,
) -> Dict[str, Union[float, np.ndarray]]:

    dist_matrix = hidden_distance_matrix(H_x, H_boundary)
    min_dist = dist_matrix.min(axis=1)
    region_id = dist_matrix.argmin(axis=1)
    avg_min_dist = float(np.mean(min_dist)) if min_dist.size else 0.0
    prox = float(1.0 / (avg_min_dist + eps)) if min_dist.size else 0.0
    hdiv = compute_entropy_from_regions(
        selected_regions=region_id,
        num_regions=H_boundary.shape[0],
        normalize=normalize_entropy,
    )

    return {
        "avg_min_dist": avg_min_dist,
        "prox": prox,
        "Hdiv": hdiv,
        "min_dist": min_dist,
        "region_id": region_id,
    }


def get_boundary_hidden_states(
    model: tf.keras.Model,
    boundary_data,
    rnn_type: Optional[str] = None,
    rnn_layer_name: Optional[str] = None,
    batch_size: int = 256,
) -> np.ndarray:

    for key in ["boundary_hiddens", "H_boundary", "h_boundaries"]:
        if key in boundary_data:
            return np.asarray(boundary_data[key], dtype=np.float32)

    if "boundary" not in boundary_data:
        raise KeyError("边界文件中缺少 boundary，无法计算隐藏状态")

    boundaries = np.asarray(boundary_data["boundary"], dtype=np.float32)
    return extract_hidden_states(
        model=model,
        x_batch=boundaries,
        rnn_type=rnn_type,
        rnn_layer_name=rnn_layer_name,
        batch_size=batch_size,
    )


# =========================================================
# 五、输入裁剪与形状辅助
# =========================================================

def infer_clip_range(
    dataset: str,
    x_reference: Optional[np.ndarray] = None,
    clip_min: Optional[float] = None,
    clip_max: Optional[float] = None,
) -> Tuple[Optional[float], Optional[float]]:

    dataset = canonical_dataset_name(dataset)

    if clip_min is not None or clip_max is not None:
        return clip_min, clip_max

    if dataset in {"mnist", "fashion_mnist"}:
        return 0.0, 1.0

    # 时间序列默认不裁剪，避免破坏标准化后的幅值
    return None, None


def clip_if_needed(
    x: np.ndarray,
    clip_min: Optional[float] = None,
    clip_max: Optional[float] = None,
) -> np.ndarray:

    if clip_min is None and clip_max is None:
        return x

    lower = -np.inf if clip_min is None else clip_min
    upper = np.inf if clip_max is None else clip_max
    return np.clip(x, lower, upper)


def ensure_3d_input(x: np.ndarray) -> np.ndarray:

    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        return x[None]
    if x.ndim == 3:
        return x
    raise ValueError(f"输入必须为 2D 或 3D，当前形状: {x.shape}")


# =========================================================
# 六、文件命名辅助
# =========================================================

def make_timestamp() -> str:
    from datetime import datetime
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def make_boundary_filename(dataset: str, rnn_type: str, timestamp: Optional[str] = None) -> str:
    dataset = canonical_dataset_name(dataset)
    rnn_type = canonical_rnn_type(rnn_type)
    timestamp = timestamp or make_timestamp()
    return f"boundaries_{dataset}_{rnn_type}_{timestamp}.npz"


def make_seed_filename(dataset: str, rnn_type: str, mode: str, timestamp: Optional[str] = None) -> str:
    dataset = canonical_dataset_name(dataset)
    rnn_type = canonical_rnn_type(rnn_type)
    timestamp = timestamp or make_timestamp()
    return f"selected_seeds_{dataset}_{rnn_type}_{mode}_{timestamp}.npz"


def make_fuzz_filename(dataset: str, rnn_type: str, mode: str, timestamp: Optional[str] = None) -> str:
    dataset = canonical_dataset_name(dataset)
    rnn_type = canonical_rnn_type(rnn_type)
    timestamp = timestamp or make_timestamp()
    return f"fuzzed_{dataset}_{rnn_type}_{mode}_{timestamp}.npz"


# =========================================================
# 七、快速自检
# =========================================================

def print_model_rnn_summary(
    model: tf.keras.Model,
    rnn_type: Optional[str] = None,
    rnn_layer_name: Optional[str] = None,
) -> None:

    print("📌 模型层结构:")
    for i, layer in enumerate(model.layers):
        print(f"  [{i:02d}] {layer.name:<30} {layer.__class__.__name__}")

    layer = get_rnn_layer(
        model=model,
        rnn_type=rnn_type,
        rnn_layer_name=rnn_layer_name,
    )
    print(f"✅ 当前使用的 RNN 隐藏状态层: {layer.name} ({layer.__class__.__name__})")


if __name__ == "__main__":
    # 仅用于手动检查，不参与实验流程。
    print("boundary_utils_configurable.py loaded successfully.")
