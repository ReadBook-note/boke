# train_model_configurable.py
# -*- coding: utf-8 -*-

import argparse
import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple, Optional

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
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, GRU, SimpleRNN, Dense, Dropout
from tensorflow.keras.datasets import mnist, fashion_mnist
from tensorflow.keras.utils import to_categorical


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

RNN_TYPES = {"lstm", "gru", "simple_rnn"}


# =========================================================
# 一、通用工具
# =========================================================

def str2bool(v):
    if isinstance(v, bool):
        return v
    return str(v).lower() in {"1", "true", "yes", "y", "t"}


def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def canonical_dataset_name(name: str) -> str:
    key = name.lower().strip()
    if key not in DATASET_ALIASES:
        raise ValueError(f"未知数据集: {name}. 可选: {sorted(set(DATASET_ALIASES.values()))}")
    return DATASET_ALIASES[key]


def normalize_labels(y_train: np.ndarray, y_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:

    y_train = np.asarray(y_train).reshape(-1)
    y_test = np.asarray(y_test).reshape(-1)

    # 若标签是 one-hot，先转为整数标签
    if y_train.ndim > 1:
        y_train = np.argmax(y_train, axis=1)
    if y_test.ndim > 1:
        y_test = np.argmax(y_test, axis=1)

    unique_labels = sorted(np.unique(np.concatenate([y_train, y_test])).tolist())
    label_map = {str(old): new for new, old in enumerate(unique_labels)}

    y_train_mapped = np.array([label_map[str(v)] for v in y_train], dtype=np.int64)
    y_test_mapped = np.array([label_map[str(v)] for v in y_test], dtype=np.int64)
    return y_train_mapped, y_test_mapped, label_map


def ensure_sequence_shape(x: np.ndarray, dataset: str) -> np.ndarray:

    x = np.asarray(x, dtype=np.float32)

    if x.ndim == 2:
        return x[..., None]

    if x.ndim == 3:
        return x

    raise ValueError(
        f"输入数据必须是 2D 或 3D，当前形状为 {x.shape}。"
        "2D 会被解释为单变量时间序列，3D 会被解释为 RNN 输入。"
    )


def apply_normalization(
    x_train: np.ndarray,
    x_test: np.ndarray,
    dataset: str,
    normalization: str,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:

    x_train = x_train.astype(np.float32)
    x_test = x_test.astype(np.float32)

    if normalization == "auto":
        normalization = "divide255" if dataset in {"mnist", "fashion_mnist"} else "none"

    stats: Dict[str, float] = {"normalization": normalization}

    if normalization == "divide255":
        x_train = x_train / 255.0
        x_test = x_test / 255.0
        stats.update({"scale": 255.0})
    elif normalization == "global_zscore":
        mean = float(np.mean(x_train))
        std = float(np.std(x_train) + 1e-8)
        x_train = (x_train - mean) / std
        x_test = (x_test - mean) / std
        stats.update({"mean": mean, "std": std})
    elif normalization == "sample_zscore":
        def _sample_z(x):
            axes = tuple(range(1, x.ndim))
            mean = np.mean(x, axis=axes, keepdims=True)
            std = np.std(x, axis=axes, keepdims=True) + 1e-8
            return (x - mean) / std
        x_train = _sample_z(x_train)
        x_test = _sample_z(x_test)
    elif normalization == "none":
        pass
    else:
        raise ValueError(
            f"未知 normalization={normalization}. "
            "可选: auto, divide255, global_zscore, sample_zscore, none"
        )

    return x_train.astype(np.float32), x_test.astype(np.float32), stats


# =========================================================
# 二、数据加载
# =========================================================

def load_keras_dataset(dataset: str):
    if dataset == "mnist":
        return mnist.load_data()
    if dataset == "fashion_mnist":
        return fashion_mnist.load_data()
    raise ValueError(f"{dataset} 不是 Keras 内置数据集")


def find_ecg5000_files(data_dir: Path) -> Tuple[Path, Path]:

    candidates = [
        ("ECG5000_TRAIN.tsv", "ECG5000_TEST.tsv"),
        ("ECG5000_TRAIN.txt", "ECG5000_TEST.txt"),
        ("ECG5000_TRAIN.csv", "ECG5000_TEST.csv"),
        ("ecg5000_train.tsv", "ecg5000_test.tsv"),
        ("ecg5000_train.txt", "ecg5000_test.txt"),
        ("ecg5000_train.csv", "ecg5000_test.csv"),
    ]

    for train_name, test_name in candidates:
        train_path = data_dir / train_name
        test_path = data_dir / test_name
        if train_path.exists() and test_path.exists():
            return train_path, test_path

    raise FileNotFoundError(
        f"未在 {data_dir} 找到 ECG5000 训练/测试文件。"
        "请放入 ECG5000_TRAIN.tsv 与 ECG5000_TEST.tsv，"
        "或通过 --ecg_train_path / --ecg_test_path 指定。"
    )


def load_ucr_file(path: Path) -> Tuple[np.ndarray, np.ndarray]:

    if not path.exists():
        raise FileNotFoundError(f"找不到文件: {path}")

    # UCR 文件常用 tab 或空格分隔；csv 则用逗号。
    if path.suffix.lower() == ".csv":
        arr = np.loadtxt(path, delimiter=",")
    else:
        arr = np.loadtxt(path)

    y = arr[:, 0]
    x = arr[:, 1:]
    return x.astype(np.float32), y


def load_ecg5000_dataset(
    data_dir: Path,
    ecg_train_path: Optional[str] = None,
    ecg_test_path: Optional[str] = None,
):
    if ecg_train_path and ecg_test_path:
        train_path = Path(ecg_train_path)
        test_path = Path(ecg_test_path)
    else:
        train_path, test_path = find_ecg5000_files(data_dir)

    x_train, y_train = load_ucr_file(train_path)
    x_test, y_test = load_ucr_file(test_path)

    return (x_train, y_train), (x_test, y_test)


def load_custom_npz(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"找不到自定义 NPZ 文件: {path}")

    data = np.load(path, allow_pickle=True)
    required_keys = ["x_train", "y_train", "x_test", "y_test"]
    missing = [k for k in required_keys if k not in data]
    if missing:
        raise KeyError(f"自定义 NPZ 必须包含 {required_keys}，缺失: {missing}")

    return (data["x_train"], data["y_train"]), (data["x_test"], data["y_test"])


def load_dataset(args):
    dataset = canonical_dataset_name(args.dataset)

    if dataset in {"mnist", "fashion_mnist"}:
        (x_train, y_train), (x_test, y_test) = load_keras_dataset(dataset)
    elif dataset == "ecg5000":
        (x_train, y_train), (x_test, y_test) = load_ecg5000_dataset(
            data_dir=Path(args.data_dir),
            ecg_train_path=args.ecg_train_path,
            ecg_test_path=args.ecg_test_path,
        )
    elif dataset == "custom_npz":
        if not args.custom_npz:
            raise ValueError("dataset=custom_npz 时必须提供 --custom_npz")
        (x_train, y_train), (x_test, y_test) = load_custom_npz(Path(args.custom_npz))
    else:
        raise ValueError(f"暂不支持数据集: {dataset}")

    x_train, x_test, norm_stats = apply_normalization(
        x_train=x_train,
        x_test=x_test,
        dataset=dataset,
        normalization=args.normalization,
    )

    x_train = ensure_sequence_shape(x_train, dataset)
    x_test = ensure_sequence_shape(x_test, dataset)

    y_train, y_test, label_map = normalize_labels(y_train, y_test)

    if args.num_classes is not None:
        num_classes = int(args.num_classes)
        if num_classes < len(label_map):
            raise ValueError(
                f"--num_classes={num_classes} 小于实际类别数 {len(label_map)}"
            )
    else:
        num_classes = len(label_map)

    y_train_onehot = to_categorical(y_train, num_classes)
    y_test_onehot = to_categorical(y_test, num_classes)

    meta = {
        "dataset": dataset,
        "num_classes": int(num_classes),
        "time_steps": int(x_train.shape[1]),
        "input_dim": int(x_train.shape[2]),
        "train_shape": list(x_train.shape),
        "test_shape": list(x_test.shape),
        "label_map": label_map,
        "normalization": norm_stats,
        "train_min": float(np.min(x_train)),
        "train_max": float(np.max(x_train)),
        "test_min": float(np.min(x_test)),
        "test_max": float(np.max(x_test)),
    }

    return x_train, y_train, y_train_onehot, x_test, y_test, y_test_onehot, meta


# =========================================================
# 三、模型构建
# =========================================================

def build_rnn_model(
    rnn_type: str,
    time_steps: int,
    input_dim: int,
    num_classes: int,
    rnn_units: int = 128,
    dense_units: int = 64,
    dropout: float = 0.2,
) -> tf.keras.Model:
    rnn_type = rnn_type.lower().strip()
    if rnn_type not in RNN_TYPES:
        raise ValueError(f"未知 rnn_type={rnn_type}. 可选: {sorted(RNN_TYPES)}")

    rnn_layer_name = f"{rnn_type}_feature"

    if rnn_type == "lstm":
        rnn_layer = LSTM(
            rnn_units,
            return_sequences=False,
            name=rnn_layer_name,
        )
    elif rnn_type == "gru":
        rnn_layer = GRU(
            rnn_units,
            return_sequences=False,
            name=rnn_layer_name,
        )
    else:
        rnn_layer = SimpleRNN(
            rnn_units,
            return_sequences=False,
            name=rnn_layer_name,
        )

    model = Sequential(
        [
            Input(shape=(time_steps, input_dim), name="sequence_input"),
            rnn_layer,
            Dropout(dropout, name="dropout_after_rnn"),
            Dense(dense_units, activation="relu", name="dense_feature"),
            Dropout(dropout, name="dropout_after_dense"),
            Dense(num_classes, activation="softmax", name="classifier"),
        ],
        name=f"{rnn_type}_classifier",
    )

    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    return model


# =========================================================
# 四、保存
# =========================================================

def export_prepared_data(
    prepared_dir: Path,
    dataset: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    enabled: bool,
) -> Dict[str, str]:

    if not enabled:
        return {}

    prepared_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "train_images": prepared_dir / f"{dataset}_train_images.npy",
        "train_labels": prepared_dir / f"{dataset}_train_labels.npy",
        "test_images": prepared_dir / f"{dataset}_test_images.npy",
        "test_labels": prepared_dir / f"{dataset}_test_labels.npy",
    }

    np.save(paths["train_images"], x_train)
    np.save(paths["train_labels"], y_train)
    np.save(paths["test_images"], x_test)
    np.save(paths["test_labels"], y_test)

    return {k: str(v) for k, v in paths.items()}


def save_training_outputs(
    model: tf.keras.Model,
    history,
    save_dir: Path,
    dataset: str,
    rnn_type: str,
    timestamp: str,
    test_loss: float,
    test_acc: float,
    args,
    meta: Dict,
    prepared_paths: Dict[str, str],
) -> Dict[str, str]:

    save_dir.mkdir(parents=True, exist_ok=True)

    # 每次训练单独建立一个运行目录：时间戳_数据集_模型
    run_dir_name = f"{timestamp}_{dataset}_{rnn_type}"
    run_dir = save_dir / run_dir_name
    run_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"{dataset}_{rnn_type}_{timestamp}"

    model_path = run_dir / f"trained_{dataset}_{rnn_type}_model_{timestamp}.h5"
    log_path = run_dir / f"train_log_{prefix}.txt"
    history_path = run_dir / f"history_{prefix}.npz"
    config_path = run_dir / f"config_{prefix}.json"

    model.save(model_path)

    history_dict = getattr(history, "history", {})
    np.savez_compressed(history_path, **{k: np.asarray(v) for k, v in history_dict.items()})

    config = {
        "timestamp": timestamp,
        "run_dir": str(run_dir),
        "run_dir_name": run_dir_name,
        "dataset": dataset,
        "rnn_type": rnn_type,
        "rnn_layer_name": f"{rnn_type}_feature",
        "model_path": str(model_path),
        "history_path": str(history_path),
        "log_path": str(log_path),
        "config_path": str(config_path),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "rnn_units": int(args.rnn_units),
        "dense_units": int(args.dense_units),
        "dropout": float(args.dropout),
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "data_meta": meta,
        "prepared_data_paths": prepared_paths,
    }

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    with open(log_path, "w", encoding="utf-8") as f:
        f.write("统一 RNN 模型训练日志\n")
        f.write("=" * 60 + "\n")
        f.write(f"训练时间: {timestamp}\n")
        f.write(f"本次运行目录: {run_dir}\n")
        f.write(f"数据集: {dataset}\n")
        f.write(f"RNN 类型: {rnn_type}\n")
        f.write(f"RNN 层名: {rnn_type}_feature\n")
        f.write(f"输入形状: ({meta['time_steps']}, {meta['input_dim']})\n")
        f.write(f"类别数: {meta['num_classes']}\n")
        f.write(f"训练集形状: {meta['train_shape']}\n")
        f.write(f"测试集形状: {meta['test_shape']}\n")
        f.write(f"归一化: {meta['normalization']}\n")
        f.write(f"训练轮数: {args.epochs}\n")
        f.write(f"批大小: {args.batch_size}\n")
        f.write(f"RNN 单元数: {args.rnn_units}\n")
        f.write(f"全连接单元数: {args.dense_units}\n")
        f.write(f"Dropout: {args.dropout}\n")
        f.write(f"测试集准确率: {test_acc:.6f}\n")
        f.write(f"测试集损失: {test_loss:.6f}\n")
        f.write(f"模型保存路径: {model_path}\n")
        f.write(f"配置保存路径: {config_path}\n")
        f.write(f"历史保存路径: {history_path}\n")
        if prepared_paths:
            f.write("预处理数据路径:\n")
            for k, v in prepared_paths.items():
                f.write(f"  {k}: {v}\n")

    return {
        "run_dir": str(run_dir),
        "model_path": str(model_path),
        "log_path": str(log_path),
        "history_path": str(history_path),
        "config_path": str(config_path),
    }

# =========================================================
# 五、主流程
# =========================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="统一 RNN 模型训练脚本：支持 MNIST / Fashion-MNIST / ECG5000 / custom_npz"
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="mnist",
        help="数据集名称：mnist, fashion_mnist, ecg5000, custom_npz",
    )
    parser.add_argument(
        "--rnn_type",
        type=str,
        default="lstm",
        choices=sorted(RNN_TYPES),
        help="循环层类型：lstm, gru, simple_rnn",
    )

    # ECG5000 / custom 数据路径
    parser.add_argument(
        "--data_dir",
        type=str,
        default="ecg5000_data",
        help="ECG5000 数据目录，默认查找 ECG5000_TRAIN/TEST 文件",
    )
    parser.add_argument("--ecg_train_path", type=str, default=None, help="ECG5000 训练文件路径")
    parser.add_argument("--ecg_test_path", type=str, default=None, help="ECG5000 测试文件路径")
    parser.add_argument("--custom_npz", type=str, default=None, help="自定义 NPZ 数据文件路径")

    # 数据处理
    parser.add_argument(
        "--normalization",
        type=str,
        default="auto",
        choices=["auto", "divide255", "global_zscore", "sample_zscore", "none"],
        help="归一化方式。auto: MNIST/Fashion 使用 divide255，ECG/custom 不归一化。",
    )
    parser.add_argument(
        "--num_classes",
        type=int,
        default=None,
        help="类别数。默认根据训练/测试标签自动推断。",
    )

    # 模型超参数
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--rnn_units", type=int, default=128)
    parser.add_argument("--dense_units", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)

    # 保存与复现
    parser.add_argument("--save_dir", type=str, default="generated_boundaries")
    parser.add_argument("--prepared_data_dir", type=str, default="prepared_data")
    parser.add_argument("--export_prepared_data", type=str2bool, default=True)
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def main():
    args = parse_args()
    dataset = canonical_dataset_name(args.dataset)
    rnn_type = args.rnn_type.lower().strip()

    set_global_seed(args.seed)

    print("🚀 开始统一 RNN 模型训练")
    print(f"📌 dataset={dataset}, rnn_type={rnn_type}, seed={args.seed}")

    x_train, y_train, y_train_onehot, x_test, y_test, y_test_onehot, meta = load_dataset(args)

    print("✅ 数据加载完成")
    print(f"   x_train={x_train.shape}, y_train={y_train.shape}")
    print(f"   x_test ={x_test.shape}, y_test ={y_test.shape}")
    print(f"   num_classes={meta['num_classes']}, input=({meta['time_steps']}, {meta['input_dim']})")
    print(f"   label_map={meta['label_map']}")
    print(f"   normalization={meta['normalization']}")

    model = build_rnn_model(
        rnn_type=rnn_type,
        time_steps=meta["time_steps"],
        input_dim=meta["input_dim"],
        num_classes=meta["num_classes"],
        rnn_units=args.rnn_units,
        dense_units=args.dense_units,
        dropout=args.dropout,
    )

    model.summary()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"🚀 开始训练，时间: {timestamp}")

    history = model.fit(
        x_train,
        y_train_onehot,
        validation_data=(x_test, y_test_onehot),
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(x_test, y_test_onehot, verbose=0)
    print(f"\n🎯 测试集准确率: {test_acc:.6f}")
    print(f"📉 测试集损失: {test_loss:.6f}")

    save_dir = Path(args.save_dir)
    prepared_dir = Path(args.prepared_data_dir) / dataset

    prepared_paths = export_prepared_data(
        prepared_dir=prepared_dir,
        dataset=dataset,
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        enabled=args.export_prepared_data,
    )

    outputs = save_training_outputs(
        model=model,
        history=history,
        save_dir=save_dir,
        dataset=dataset,
        rnn_type=rnn_type,
        timestamp=timestamp,
        test_loss=test_loss,
        test_acc=test_acc,
        args=args,
        meta=meta,
        prepared_paths=prepared_paths,
    )

    print("\n✅ 训练完成")
    print(f"📁 本次运行目录: {outputs['run_dir']}")
    print(f"💾 模型文件: {outputs['model_path']}")
    print(f"🧾 训练日志: {outputs['log_path']}")
    print(f"📄 配置文件: {outputs['config_path']}")
    print(f"📊 训练历史: {outputs['history_path']}")

    if prepared_paths:
        print("📦 已导出预处理数据，供后续边界构造/种子选择使用：")
        for k, v in prepared_paths.items():
            print(f"   {k}: {v}")


if __name__ == "__main__":
    main()
