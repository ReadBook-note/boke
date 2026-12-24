# exp3_retrain_eval.py
# -*- coding: utf-8 -*-
"""
Exp3: Robustness improvement via retraining with generated samples.

实验目标：
    使用不同方法生成的样本扩充原始训练集，对同一个原始模型进行微调再训练；
    然后统一在：
        1) 原始测试集
        2) DBFuzz-heldout 高风险测试集
        3) 混合测试集：800个原始测试样本 + 200个DBFuzz-heldout样本
    上计算 Accuracy / Precision / Recall / F1，并输出混合测试集 Accuracy 绝对提升百分点。

默认配置：
    - 每种方法增强训练样本数：800
    - DBFuzz-heldout 高风险测试样本数：200
    - 再训练方式：原始训练集 + 800 个生成样本
    - epochs=5, batch_size=128, learning_rate=1e-4
    - Precision / Recall / F1 默认采用 macro 平均

注意：
    1. 所有再训练模型都从同一个原始模型权重开始，保证公平。
    2. DBFuzz 样本会被划分为 train/heldout：
         DBFuzz-train: 用于 DBFuzz-Retrain
         DBFuzz-heldout: 用于所有模型统一鲁棒性评价
    3. DBFuzz-heldout 不会加入任何模型的训练集。
    4. 生成样本 npz 通常需要包含 fuzzed 和 labels 字段；
       如果字段名不同，可用 --x_key / --y_key 指定。

示例：
python exp3_retrain_eval.py ^
  --dataset mnist ^
  --rnn_type lstm ^
  --model_path generated_boundaries/20260615_100525_mnist_lstm/trained_mnist_lstm_model_20260615_100525.h5 ^
  --random_file Baselines/Results/mnist_lstm/.../fuzzed_dataset.npz ^
  --testrnn_file Baselines/Results/mnist_lstm/.../fuzzed_dataset.npz ^
  --rnntest_file Baselines/Results/mnist_lstm/.../fuzzed_dataset.npz ^
  --deepvec_file Baselines/Results/mnist_lstm/.../fuzzed_dataset.npz ^
  --dbfuzz_file Exp1/Results/mnist_lstm/.../fuzzed_dataset.npz ^
  --augment_size 800 ^
  --heldout_size 200 ^
  --epochs 5 ^
  --batch_size 128 ^
  --learning_rate 1e-4
"""

import argparse
import copy
import csv
import json
import os
import random
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# NumPy >= 1.24 compatibility for older TF versions
with warnings.catch_warnings():
    warnings.simplefilter("ignore", FutureWarning)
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


# =========================================================
# Basic utilities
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
    name = str(name).lower().replace("-", "_")
    aliases = {
        "fashion": "fashion_mnist",
        "fmnist": "fashion_mnist",
        "fashionmnist": "fashion_mnist",
        "ecg": "ecg5000",
    }
    return aliases.get(name, name)


def canonical_rnn_type(name: str) -> str:
    name = str(name).lower().replace("-", "_")
    aliases = {
        "lstm": "lstm",
        "gru": "gru",
        "rnn": "simple_rnn",
        "simple": "simple_rnn",
        "simple_rnn": "simple_rnn",
    }
    return aliases.get(name, name)


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def ensure_2d_labels(y: np.ndarray, num_classes: Optional[int] = None) -> np.ndarray:
    """Convert labels to integer labels [0, C-1] when possible."""
    y = np.asarray(y)
    if y.ndim > 1:
        y = np.argmax(y, axis=1)
    y = y.reshape(-1).astype(np.int64)

    # ECG5000 raw labels sometimes are 1..5. Convert to 0..4 if needed.
    if num_classes is not None and len(y) > 0:
        if y.min() == 1 and y.max() == num_classes:
            y = y - 1
    return y.astype(np.int64)


def align_x_shape(x: np.ndarray, target_shape: Tuple[int, ...]) -> np.ndarray:
    """
    Make generated samples match the model input shape excluding batch.
    """
    x = np.asarray(x, dtype=np.float32)
    target_shape = tuple(int(v) for v in target_shape)

    if tuple(x.shape[1:]) == target_shape:
        return x.astype(np.float32)

    # Add channel dim if needed, e.g. (N, 140) -> (N, 140, 1)
    if len(x.shape) == len(target_shape) and target_shape[-1] == 1:
        try:
            x2 = x.reshape((x.shape[0],) + target_shape)
            return x2.astype(np.float32)
        except Exception:
            pass

    # MNIST/Fashion flattened fallback
    if np.prod(x.shape[1:]) == np.prod(target_shape):
        return x.reshape((x.shape[0],) + target_shape).astype(np.float32)

    raise ValueError(f"Cannot align x shape {x.shape[1:]} to target model input shape {target_shape}")


# =========================================================
# Dataset loading
# =========================================================

def load_npy_if_exists(path: Path):
    if path.exists():
        return np.load(path, allow_pickle=True)
    return None


def find_first_existing(paths: List[Path]) -> Optional[Path]:
    for p in paths:
        if p.exists():
            return p
    return None


def load_prepared_dataset(dataset: str, prepared_root: str, num_classes: int):
    """
    Try loading prepared_data first.
    Expected common filenames:
        prepared_data/{dataset}/{dataset}_train_images.npy
        prepared_data/{dataset}/{dataset}_train_labels.npy
        prepared_data/{dataset}/{dataset}_test_images.npy
        prepared_data/{dataset}/{dataset}_test_labels.npy
    """
    root = Path(prepared_root)
    droot = root / dataset

    train_x_path = find_first_existing([
        droot / f"{dataset}_train_images.npy",
        droot / "train_images.npy",
        droot / "x_train.npy",
        droot / "X_train.npy",
    ])
    train_y_path = find_first_existing([
        droot / f"{dataset}_train_labels.npy",
        droot / "train_labels.npy",
        droot / "y_train.npy",
        droot / "Y_train.npy",
    ])
    test_x_path = find_first_existing([
        droot / f"{dataset}_test_images.npy",
        droot / "test_images.npy",
        droot / "x_test.npy",
        droot / "X_test.npy",
    ])
    test_y_path = find_first_existing([
        droot / f"{dataset}_test_labels.npy",
        droot / "test_labels.npy",
        droot / "y_test.npy",
        droot / "Y_test.npy",
    ])

    if all([train_x_path, train_y_path, test_x_path, test_y_path]):
        print(f"✅ 使用 prepared_data 加载数据集: {droot}")
        x_train = np.load(train_x_path, allow_pickle=True).astype(np.float32)
        y_train = ensure_2d_labels(np.load(train_y_path, allow_pickle=True), num_classes)
        x_test = np.load(test_x_path, allow_pickle=True).astype(np.float32)
        y_test = ensure_2d_labels(np.load(test_y_path, allow_pickle=True), num_classes)
        return x_train, y_train, x_test, y_test

    return None


def load_ecg5000_from_txt(data_root: str, num_classes: int):
    root = Path(data_root)
    train_path = find_first_existing([
        root / "ECG5000_TRAIN.txt",
        root / "ECG5000_TRAIN(1).txt",
        root / "ecg5000_train.txt",
    ])
    test_path = find_first_existing([
        root / "ECG5000_TEST.txt",
        root / "ECG5000_TEST(1).txt",
        root / "ecg5000_test.txt",
    ])
    if not train_path or not test_path:
        return None

    print(f"✅ 使用 ECG5000 txt 加载数据: {train_path}, {test_path}")
    train = np.loadtxt(train_path)
    test = np.loadtxt(test_path)

    y_train_raw = train[:, 0].astype(np.int64)
    x_train = train[:, 1:].astype(np.float32)
    y_test_raw = test[:, 0].astype(np.int64)
    x_test = test[:, 1:].astype(np.float32)

    # Map labels to 0..C-1. ECG5000 labels are often 1..5 or {-1,1,2,3,4}.
    all_labels = sorted(list(set(y_train_raw.tolist() + y_test_raw.tolist())))
    mapping = {lab: i for i, lab in enumerate(all_labels)}
    y_train = np.array([mapping[v] for v in y_train_raw], dtype=np.int64)
    y_test = np.array([mapping[v] for v in y_test_raw], dtype=np.int64)

    x_train = x_train.reshape((x_train.shape[0], x_train.shape[1], 1)).astype(np.float32)
    x_test = x_test.reshape((x_test.shape[0], x_test.shape[1], 1)).astype(np.float32)

    if len(all_labels) != num_classes:
        print(f"⚠️ ECG5000 标签类别数 {len(all_labels)} 与模型输出 {num_classes} 不一致，请检查数据预处理。")

    return x_train, y_train, x_test, y_test


def load_dataset(dataset: str, model_input_shape: Tuple[int, ...], num_classes: int, args):
    dataset = canonical_dataset_name(dataset)

    prepared = load_prepared_dataset(dataset, args.prepared_root, num_classes)
    if prepared is not None:
        x_train, y_train, x_test, y_test = prepared
    elif dataset == "mnist":
        print("✅ 使用 tf.keras.datasets.mnist 加载数据")
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
        x_train = x_train.astype(np.float32) / 255.0
        x_test = x_test.astype(np.float32) / 255.0
        y_train = ensure_2d_labels(y_train, num_classes)
        y_test = ensure_2d_labels(y_test, num_classes)
    elif dataset == "fashion_mnist":
        print("✅ 使用 tf.keras.datasets.fashion_mnist 加载数据")
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
        x_train = x_train.astype(np.float32) / 255.0
        x_test = x_test.astype(np.float32) / 255.0
        y_train = ensure_2d_labels(y_train, num_classes)
        y_test = ensure_2d_labels(y_test, num_classes)
    elif dataset == "ecg5000":
        txt = load_ecg5000_from_txt(args.data_root, num_classes)
        if txt is None:
            raise FileNotFoundError(
                "Cannot load ECG5000. Please provide prepared_data or ECG5000_TRAIN.txt / ECG5000_TEST.txt via --data_root."
            )
        x_train, y_train, x_test, y_test = txt
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    x_train = align_x_shape(x_train, model_input_shape)
    x_test = align_x_shape(x_test, model_input_shape)
    y_train = ensure_2d_labels(y_train, num_classes)
    y_test = ensure_2d_labels(y_test, num_classes)

    print(f"✅ dataset loaded: x_train={x_train.shape}, y_train={y_train.shape}, x_test={x_test.shape}, y_test={y_test.shape}")
    return x_train.astype(np.float32), y_train, x_test.astype(np.float32), y_test


# =========================================================
# Generated sample loading and splitting
# =========================================================

def load_generated_npz(path: str, model_input_shape: Tuple[int, ...], num_classes: int, x_key: str = "fuzzed", y_key: str = "labels"):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Generated sample file not found: {path}")
    data = np.load(path, allow_pickle=True)

    if x_key in data:
        x = data[x_key]
    elif "fuzzed" in data:
        x = data["fuzzed"]
    elif "x" in data:
        x = data["x"]
    elif "X" in data:
        x = data["X"]
    else:
        raise KeyError(f"Cannot find generated samples in {path}. Available keys: {list(data.keys())}")

    if y_key in data:
        y = data[y_key]
    elif "labels" in data:
        y = data["labels"]
    elif "y" in data:
        y = data["y"]
    elif "Y" in data:
        y = data["Y"]
    else:
        raise KeyError(f"Cannot find labels in {path}. Available keys: {list(data.keys())}")

    x = align_x_shape(x, model_input_shape)
    y = ensure_2d_labels(y, num_classes)

    if len(x) != len(y):
        raise ValueError(f"x/y length mismatch in {path}: {len(x)} vs {len(y)}")

    return x.astype(np.float32), y.astype(np.int64)


def sample_indices(n: int, k: int, seed: int, shuffle: bool = True):
    if k > n:
        raise ValueError(f"Need {k} samples, but only {n} available.")
    idx = np.arange(n, dtype=np.int64)
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(idx)
    return idx[:k]


def split_dbfuzz_train_heldout(x_db: np.ndarray, y_db: np.ndarray, augment_size: int, heldout_size: int, seed: int):
    need = augment_size + heldout_size
    if len(x_db) < need:
        raise ValueError(
            f"DBFuzz samples not enough: need augment_size + heldout_size = {need}, got {len(x_db)}."
        )
    idx = np.arange(len(x_db), dtype=np.int64)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    train_idx = idx[:augment_size]
    heldout_idx = idx[augment_size:augment_size + heldout_size]
    return (
        x_db[train_idx], y_db[train_idx],
        x_db[heldout_idx], y_db[heldout_idx],
        train_idx, heldout_idx
    )


def sample_original_for_mixed_test(
    y_test: np.ndarray,
    n_select: int,
    seed: int,
    mode: str = "auto",
    dataset: str = "",
    num_classes: Optional[int] = None,
):
    """
    Select original-test samples for the mixed test set.

    mode:
        - auto: balanced for MNIST/Fashion-MNIST, proportional for ECG5000/others
        - balanced: select near-equal samples per class
        - proportional: preserve original test-set class distribution
        - random: random sample without class control
    """
    y_test = ensure_2d_labels(y_test, num_classes)
    n_total = len(y_test)
    if n_select > n_total:
        raise ValueError(f"Need {n_select} original test samples, but only {n_total} available.")

    rng = np.random.default_rng(seed)
    dataset = canonical_dataset_name(dataset)

    if mode == "auto":
        if dataset in {"mnist", "fashion_mnist"}:
            mode = "balanced"
        else:
            mode = "proportional"

    all_idx = np.arange(n_total, dtype=np.int64)

    if mode == "random":
        rng.shuffle(all_idx)
        return np.sort(all_idx[:n_select])

    classes = np.unique(y_test)
    class_to_idx = {}
    for c in classes:
        idx_c = np.where(y_test == c)[0]
        rng.shuffle(idx_c)
        class_to_idx[int(c)] = idx_c

    selected = []

    if mode == "balanced":
        base = n_select // len(classes)
        remainder = n_select % len(classes)
        for i, c in enumerate(classes):
            take = base + (1 if i < remainder else 0)
            idx_c = class_to_idx[int(c)]
            if len(idx_c) < take:
                raise ValueError(
                    f"Class {c} has only {len(idx_c)} samples, cannot take {take}. "
                    f"Use --mixed_sample_mode proportional or random."
                )
            selected.extend(idx_c[:take].tolist())

    elif mode == "proportional":
        counts = np.array([len(class_to_idx[int(c)]) for c in classes], dtype=np.float64)
        raw = counts / counts.sum() * n_select
        take_counts = np.floor(raw).astype(int)
        remainder = n_select - int(take_counts.sum())
        frac_order = np.argsort(-(raw - take_counts))
        for j in frac_order[:remainder]:
            take_counts[j] += 1
        for c, take in zip(classes, take_counts):
            idx_c = class_to_idx[int(c)]
            selected.extend(idx_c[:min(int(take), len(idx_c))].tolist())
        if len(selected) < n_select:
            selected_set = set(selected)
            remaining = np.array([i for i in all_idx if i not in selected_set], dtype=np.int64)
            rng.shuffle(remaining)
            selected.extend(remaining[:n_select - len(selected)].tolist())
    else:
        raise ValueError("--mixed_sample_mode must be auto, balanced, proportional, or random")

    selected = np.array(selected[:n_select], dtype=np.int64)
    rng.shuffle(selected)
    return selected


def format_improvement_percent(delta: float) -> float:
    """Convert absolute accuracy delta to percentage points."""
    return float(delta * 100.0)


# =========================================================
# Metrics
# =========================================================

def confusion_matrix_np(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if 0 <= int(t) < num_classes and 0 <= int(p) < num_classes:
            cm[int(t), int(p)] += 1
    return cm


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int, average: str = "macro"):
    y_true = ensure_2d_labels(y_true, num_classes)
    y_pred = ensure_2d_labels(y_pred, num_classes)

    cm = confusion_matrix_np(y_true, y_pred, num_classes)
    support = cm.sum(axis=1)

    precision_c = np.zeros(num_classes, dtype=np.float64)
    recall_c = np.zeros(num_classes, dtype=np.float64)
    f1_c = np.zeros(num_classes, dtype=np.float64)

    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp

        precision_c[c] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall_c[c] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_c[c] = (
            2 * precision_c[c] * recall_c[c] / (precision_c[c] + recall_c[c])
            if (precision_c[c] + recall_c[c]) > 0 else 0.0
        )

    accuracy = float(np.mean(y_true == y_pred))

    average = str(average).lower()
    if average == "macro":
        precision = float(np.mean(precision_c))
        recall = float(np.mean(recall_c))
        f1 = float(np.mean(f1_c))
    elif average == "weighted":
        weights = support / max(1, support.sum())
        precision = float(np.sum(precision_c * weights))
        recall = float(np.sum(recall_c * weights))
        f1 = float(np.sum(f1_c * weights))
    elif average == "micro":
        # For single-label multiclass, micro P/R/F1 == accuracy.
        precision = accuracy
        recall = accuracy
        f1 = accuracy
    else:
        raise ValueError("average must be macro, weighted, or micro.")

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "per_class_precision": precision_c.tolist(),
        "per_class_recall": recall_c.tolist(),
        "per_class_f1": f1_c.tolist(),
        "support": support.tolist(),
        "confusion_matrix": cm.tolist(),
    }


def predict_labels(model: tf.keras.Model, x: np.ndarray, batch_size: int):
    probs = model.predict(x.astype(np.float32), batch_size=batch_size, verbose=0)
    pred = np.argmax(probs, axis=1).astype(np.int64)
    return pred


def evaluate_model(model, x, y, num_classes: int, batch_size: int, average: str):
    pred = predict_labels(model, x, batch_size)
    return compute_classification_metrics(y, pred, num_classes, average=average)


# =========================================================
# Model retraining
# =========================================================

def compile_model(model: tf.keras.Model, learning_rate: float):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def clone_model_from_original(original_model: tf.keras.Model, learning_rate: float):
    """
    Clone model architecture and weights so every retraining source starts from the same original model.
    Fallback: if clone fails, use tf.keras.models.clone_model.
    """
    cloned = tf.keras.models.clone_model(original_model)
    cloned.build(original_model.input_shape)
    cloned.set_weights(original_model.get_weights())
    compile_model(cloned, learning_rate)
    return cloned


def retrain_one_source(
    original_model: tf.keras.Model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_aug: np.ndarray,
    y_aug: np.ndarray,
    args,
    source_name: str,
    out_dir: Path,
):
    x_combined = np.concatenate([x_train, x_aug], axis=0).astype(np.float32)
    y_combined = np.concatenate([y_train, y_aug], axis=0).astype(np.int64)

    model = clone_model_from_original(original_model, args.learning_rate)

    callbacks = []
    if args.use_early_stopping:
        callbacks.append(tf.keras.callbacks.EarlyStopping(
            monitor="loss",
            patience=2,
            restore_best_weights=True,
        ))

    print(f"\n🔁 Retraining with {source_name}: train={x_train.shape[0]} + aug={x_aug.shape[0]} = {x_combined.shape[0]}")
    history = model.fit(
        x_combined,
        y_combined,
        epochs=args.epochs,
        batch_size=args.batch_size,
        shuffle=True,
        verbose=args.verbose,
        callbacks=callbacks,
    )

    model_path = out_dir / f"retrained_{source_name}.h5"
    if args.save_models:
        model.save(model_path)
        print(f"💾 saved model: {model_path}")

    return model, {
        "model_path": str(model_path) if args.save_models else None,
        "history": {k: [float(vv) for vv in v] for k, v in history.history.items()},
    }


# =========================================================
# Main experiment
# =========================================================

def build_sources_from_args(args) -> Dict[str, str]:
    sources = {}
    fixed = [
        ("Random", args.random_file),
        ("Testrnn", args.testrnn_file),
        ("RNN-Test", args.rnntest_file),
        ("DeepVec", args.deepvec_file),
        ("DBFuzz", args.dbfuzz_file),
    ]
    for name, path in fixed:
        if path:
            sources[name] = path

    # Optional repeated custom sources: Name=path
    if args.source:
        for item in args.source:
            if "=" not in item:
                raise ValueError(f"--source must be in Name=path format, got: {item}")
            name, path = item.split("=", 1)
            sources[name.strip()] = path.strip()

    if "DBFuzz" not in sources:
        raise ValueError("DBFuzz file is required. Provide --dbfuzz_file path/to/fuzzed_dataset.npz")

    return sources


def run(args):
    set_global_seed(args.random_seed)
    args.dataset = canonical_dataset_name(args.dataset)
    args.rnn_type = canonical_rnn_type(args.rnn_type)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) / f"{args.dataset}_{args.rnn_type}" / f"{timestamp}_exp3_retrain"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("🚀 Exp3: Retraining robustness evaluation")
    print(f"📌 dataset={args.dataset}, rnn_type={args.rnn_type}")
    print(f"📌 augment_size={args.augment_size}, heldout_size={args.heldout_size}")
    print(f"📌 epochs={args.epochs}, batch_size={args.batch_size}, lr={args.learning_rate}")
    print(f"📁 out_dir={out_dir}")

    if not Path(args.model_path).exists():
        raise FileNotFoundError(f"model_path not found: {args.model_path}")

    original_model = tf.keras.models.load_model(args.model_path, compile=False)
    compile_model(original_model, args.learning_rate)

    model_input_shape = tuple(int(v) for v in original_model.input_shape[1:])
    num_classes = int(original_model.output_shape[-1])
    print(f"✅ model loaded: input_shape={model_input_shape}, num_classes={num_classes}")

    x_train, y_train, x_test, y_test = load_dataset(args.dataset, model_input_shape, num_classes, args)

    sources = build_sources_from_args(args)
    print("✅ retrain sources:")
    for k, v in sources.items():
        print(f"   - {k}: {v}")

    # Load DBFuzz and split into train/heldout first.
    x_db, y_db = load_generated_npz(
        sources["DBFuzz"],
        model_input_shape=model_input_shape,
        num_classes=num_classes,
        x_key=args.x_key,
        y_key=args.y_key,
    )
    x_db_train, y_db_train, x_db_heldout, y_db_heldout, db_train_idx, db_heldout_idx = split_dbfuzz_train_heldout(
        x_db, y_db,
        augment_size=args.augment_size,
        heldout_size=args.heldout_size,
        seed=args.split_seed,
    )
    print(f"✅ DBFuzz split: train={x_db_train.shape}, heldout={x_db_heldout.shape}")

    # Save heldout set for reproducibility.
    heldout_path = out_dir / "dbfuzz_heldout.npz"
    np.savez_compressed(
        heldout_path,
        x=x_db_heldout,
        y=y_db_heldout,
        db_train_idx=db_train_idx,
        db_heldout_idx=db_heldout_idx,
        source_file=np.array(sources["DBFuzz"]),
    )
    print(f"💾 DBFuzz-heldout saved: {heldout_path}")

    # Build mixed test set: original-test subset + DBFuzz-heldout.
    # This follows a DeepVec-like mixed evaluation idea and reduces instability from a 200-sample heldout set.
    orig_mix_idx = sample_original_for_mixed_test(
        y_test=y_test,
        n_select=args.orig_mix_size,
        seed=args.mixed_seed,
        mode=args.mixed_sample_mode,
        dataset=args.dataset,
        num_classes=num_classes,
    )
    x_orig_mix = x_test[orig_mix_idx]
    y_orig_mix = y_test[orig_mix_idx]

    x_mixed = np.concatenate([x_orig_mix, x_db_heldout], axis=0).astype(np.float32)
    y_mixed = np.concatenate([y_orig_mix, y_db_heldout], axis=0).astype(np.int64)
    mixed_component = np.array(
        ["original"] * len(x_orig_mix) + ["dbfuzz_heldout"] * len(x_db_heldout),
        dtype=object,
    )

    mixed_idx = np.arange(len(x_mixed), dtype=np.int64)
    mixed_rng = np.random.default_rng(args.mixed_seed)
    mixed_rng.shuffle(mixed_idx)
    x_mixed = x_mixed[mixed_idx]
    y_mixed = y_mixed[mixed_idx]
    mixed_component = mixed_component[mixed_idx]

    mixed_path = out_dir / "mixed_test_set.npz"
    np.savez_compressed(
        mixed_path,
        x=x_mixed,
        y=y_mixed,
        component=mixed_component,
        original_test_indices=orig_mix_idx,
        dbfuzz_heldout_idx=db_heldout_idx,
        orig_mix_size=np.array(args.orig_mix_size),
        heldout_size=np.array(args.heldout_size),
        mixed_sample_mode=np.array(args.mixed_sample_mode),
    )
    print(f"💾 mixed test set saved: {mixed_path} | x={x_mixed.shape}, original={len(x_orig_mix)}, dbfuzz_heldout={len(x_db_heldout)}")


    # Prepare augmented samples for each source.
    aug_data = {}
    for name, path in sources.items():
        if name == "DBFuzz":
            aug_data[name] = (x_db_train, y_db_train)
            continue

        x_gen, y_gen = load_generated_npz(
            path,
            model_input_shape=model_input_shape,
            num_classes=num_classes,
            x_key=args.x_key,
            y_key=args.y_key,
        )
        idx = sample_indices(len(x_gen), args.augment_size, seed=args.split_seed, shuffle=True)
        aug_data[name] = (x_gen[idx], y_gen[idx])
        print(f"✅ {name}: loaded={x_gen.shape}, selected_for_retrain={len(idx)}")

    # Evaluate original model.
    results = []
    model_artifacts = {}

    print("\n📊 Evaluating Original model...")
    original_test_metrics = evaluate_model(original_model, x_test, y_test, num_classes, args.batch_size, args.average)
    original_robust_metrics = evaluate_model(original_model, x_db_heldout, y_db_heldout, num_classes, args.batch_size, args.average)
    original_mixed_metrics = evaluate_model(original_model, x_mixed, y_mixed, num_classes, args.batch_size, args.average)

    results.append({
        "dataset": args.dataset,
        "rnn_type": args.rnn_type,
        "retrain_source": "Original",
        "num_aug_train": 0,
        "test_accuracy": original_test_metrics["accuracy"],
        "test_precision": original_test_metrics["precision"],
        "test_recall": original_test_metrics["recall"],
        "test_f1": original_test_metrics["f1"],
        "robust_accuracy": original_robust_metrics["accuracy"],
        "robust_precision": original_robust_metrics["precision"],
        "robust_recall": original_robust_metrics["recall"],
        "robust_f1": original_robust_metrics["f1"],
        "mixed_accuracy": original_mixed_metrics["accuracy"],
        "mixed_precision": original_mixed_metrics["precision"],
        "mixed_recall": original_mixed_metrics["recall"],
        "mixed_f1": original_mixed_metrics["f1"],
        "mixed_accuracy_delta": 0.0,
        "mixed_accuracy_improvement_pct_points": 0.0,
    })
    model_artifacts["Original"] = {
        "test_metrics_full": original_test_metrics,
        "robust_metrics_full": original_robust_metrics,
        "mixed_metrics_full": original_mixed_metrics,
        "model_path": args.model_path,
    }

    # Retrain and evaluate every source.
    for name, (x_aug, y_aug) in aug_data.items():
        source_dir_name = name.replace("/", "_").replace(" ", "_").replace("*", "")
        retrained_model, artifact = retrain_one_source(
            original_model=original_model,
            x_train=x_train,
            y_train=y_train,
            x_aug=x_aug,
            y_aug=y_aug,
            args=args,
            source_name=source_dir_name,
            out_dir=out_dir,
        )

        print(f"📊 Evaluating retrained model: {name}")
        test_metrics = evaluate_model(retrained_model, x_test, y_test, num_classes, args.batch_size, args.average)
        robust_metrics = evaluate_model(retrained_model, x_db_heldout, y_db_heldout, num_classes, args.batch_size, args.average)
        mixed_metrics = evaluate_model(retrained_model, x_mixed, y_mixed, num_classes, args.batch_size, args.average)
        mixed_acc_delta = mixed_metrics["accuracy"] - original_mixed_metrics["accuracy"]

        results.append({
            "dataset": args.dataset,
            "rnn_type": args.rnn_type,
            "retrain_source": name,
            "num_aug_train": int(len(x_aug)),
            "test_accuracy": test_metrics["accuracy"],
            "test_precision": test_metrics["precision"],
            "test_recall": test_metrics["recall"],
            "test_f1": test_metrics["f1"],
            "robust_accuracy": robust_metrics["accuracy"],
            "robust_precision": robust_metrics["precision"],
            "robust_recall": robust_metrics["recall"],
            "robust_f1": robust_metrics["f1"],
            "mixed_accuracy": mixed_metrics["accuracy"],
            "mixed_precision": mixed_metrics["precision"],
            "mixed_recall": mixed_metrics["recall"],
            "mixed_f1": mixed_metrics["f1"],
            "mixed_accuracy_delta": mixed_acc_delta,
            "mixed_accuracy_improvement_pct_points": format_improvement_percent(mixed_acc_delta),
        })
        model_artifacts[name] = {
            **artifact,
            "test_metrics_full": test_metrics,
            "robust_metrics_full": robust_metrics,
            "mixed_metrics_full": mixed_metrics,
        }

        # Clear session pressure a bit while keeping original_model object.
        tf.keras.backend.clear_session()

        # Reload original model after session clear to avoid graph issues in old TF.
        original_model = tf.keras.models.load_model(args.model_path, compile=False)
        compile_model(original_model, args.learning_rate)

    # Save tables.
    all_csv = out_dir / "metrics_all.csv"
    test_csv = out_dir / "metrics_original_test.csv"
    robust_csv = out_dir / "metrics_dbfuzz_heldout.csv"
    mixed_csv = out_dir / "metrics_mixed_test.csv"
    improvement_csv = out_dir / "accuracy_improvement_mixed_test.csv"
    json_path = out_dir / "metrics.json"

    fieldnames = [
        "dataset", "rnn_type", "retrain_source", "num_aug_train",
        "test_accuracy", "test_precision", "test_recall", "test_f1",
        "robust_accuracy", "robust_precision", "robust_recall", "robust_f1",
        "mixed_accuracy", "mixed_precision", "mixed_recall", "mixed_f1",
        "mixed_accuracy_delta", "mixed_accuracy_improvement_pct_points",
    ]
    with open(all_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    with open(test_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "dataset", "rnn_type", "retrain_source", "num_aug_train",
            "accuracy", "precision", "recall", "f1"
        ])
        writer.writeheader()
        for r in results:
            writer.writerow({
                "dataset": r["dataset"],
                "rnn_type": r["rnn_type"],
                "retrain_source": r["retrain_source"],
                "num_aug_train": r["num_aug_train"],
                "accuracy": r["test_accuracy"],
                "precision": r["test_precision"],
                "recall": r["test_recall"],
                "f1": r["test_f1"],
            })

    with open(robust_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "dataset", "rnn_type", "retrain_source", "num_aug_train",
            "accuracy", "precision", "recall", "f1"
        ])
        writer.writeheader()
        for r in results:
            writer.writerow({
                "dataset": r["dataset"],
                "rnn_type": r["rnn_type"],
                "retrain_source": r["retrain_source"],
                "num_aug_train": r["num_aug_train"],
                "accuracy": r["robust_accuracy"],
                "precision": r["robust_precision"],
                "recall": r["robust_recall"],
                "f1": r["robust_f1"],
            })

    with open(mixed_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "dataset", "rnn_type", "retrain_source", "num_aug_train",
            "accuracy", "precision", "recall", "f1",
            "accuracy_delta", "accuracy_improvement_pct_points"
        ])
        writer.writeheader()
        for r in results:
            writer.writerow({
                "dataset": r["dataset"],
                "rnn_type": r["rnn_type"],
                "retrain_source": r["retrain_source"],
                "num_aug_train": r["num_aug_train"],
                "accuracy": r["mixed_accuracy"],
                "precision": r["mixed_precision"],
                "recall": r["mixed_recall"],
                "f1": r["mixed_f1"],
                "accuracy_delta": r["mixed_accuracy_delta"],
                "accuracy_improvement_pct_points": r["mixed_accuracy_improvement_pct_points"],
            })

    with open(improvement_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "dataset", "rnn_type", "method", "accuracy_improvement_pct_points"
        ])
        writer.writeheader()
        for r in results:
            if r["retrain_source"] == "Original":
                continue
            writer.writerow({
                "dataset": r["dataset"],
                "rnn_type": r["rnn_type"],
                "method": r["retrain_source"],
                "accuracy_improvement_pct_points": r["mixed_accuracy_improvement_pct_points"],
            })

    meta = {
        "timestamp": timestamp,
        "dataset": args.dataset,
        "rnn_type": args.rnn_type,
        "model_path": args.model_path,
        "input_shape": model_input_shape,
        "num_classes": num_classes,
        "augment_size": args.augment_size,
        "heldout_size": args.heldout_size,
        "orig_mix_size": args.orig_mix_size,
        "mixed_test_size": int(len(x_mixed)),
        "mixed_sample_mode": args.mixed_sample_mode,
        "mixed_test_path": str(mixed_path),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "average": args.average,
        "sources": sources,
        "dbfuzz_heldout_path": str(heldout_path),
        "results": results,
        "artifacts": model_artifacts,
        "paths": {
            "out_dir": str(out_dir),
            "metrics_all_csv": str(all_csv),
            "metrics_original_test_csv": str(test_csv),
            "metrics_dbfuzz_heldout_csv": str(robust_csv),
            "metrics_mixed_test_csv": str(mixed_csv),
            "accuracy_improvement_mixed_test_csv": str(improvement_csv),
            "metrics_json": str(json_path),
        },
    }
    json_path.write_text(json.dumps(to_jsonable(meta), ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n✅ Exp3 completed")
    print(f"📁 out_dir: {out_dir}")
    print(f"📄 all metrics: {all_csv}")
    print(f"📄 original test table: {test_csv}")
    print(f"📄 DBFuzz-heldout table: {robust_csv}")
    print(f"📄 mixed test table: {mixed_csv}")
    print(f"📄 mixed accuracy improvement table: {improvement_csv}")
    print(f"📄 metrics json: {json_path}")

    print("\n📊 Summary:")
    for r in results:
        print(
            f"  {r['retrain_source']:<10} | "
            f"Test Acc/F1={r['test_accuracy']:.4f}/{r['test_f1']:.4f} | "
            f"Robust Acc/F1={r['robust_accuracy']:.4f}/{r['robust_f1']:.4f} | "
            f"Mixed Acc Δ={r['mixed_accuracy_improvement_pct_points']:+.2f}pp"
        )

    return meta


def parse_args():
    p = argparse.ArgumentParser(description="Exp3 retraining evaluation with Accuracy / Precision / Recall / F1")

    p.add_argument("--dataset", type=str, required=True, help="mnist / fashion_mnist / ecg5000")
    p.add_argument("--rnn_type", type=str, required=True, help="lstm / gru")
    p.add_argument("--model_path", type=str, required=True)

    # Generated sample files.
    p.add_argument("--random_file", type=str, default=None)
    p.add_argument("--testrnn_file", type=str, default=None)
    p.add_argument("--rnntest_file", type=str, default=None)
    p.add_argument("--deepvec_file", type=str, default=None)
    p.add_argument("--dbfuzz_file", type=str, required=True)
    p.add_argument("--source", action="append", default=None,
                   help="Optional extra source in Name=path format. Can be repeated.")

    # Keys in generated npz files.
    p.add_argument("--x_key", type=str, default="fuzzed")
    p.add_argument("--y_key", type=str, default="labels")

    # Dataset location.
    p.add_argument("--prepared_root", type=str, default="prepared_data")
    p.add_argument("--data_root", type=str, default=".")

    # Exp3 settings.
    p.add_argument("--augment_size", type=int, default=800)
    p.add_argument("--heldout_size", type=int, default=200)
    p.add_argument("--orig_mix_size", type=int, default=800,
                   help="Number of original test samples included in the mixed test set.")
    p.add_argument("--mixed_sample_mode", type=str, default="auto",
                   choices=["auto", "balanced", "proportional", "random"],
                   help="How to sample original test samples for mixed test. auto=balanced for MNIST/Fashion, proportional for ECG5000.")
    p.add_argument("--mixed_seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--average", type=str, default="macro", choices=["macro", "weighted", "micro"])

    # Output.
    p.add_argument("--out_dir", type=str, default="Exp3/Results")
    p.add_argument("--save_models", type=str2bool, default=True)

    # Reproducibility.
    p.add_argument("--random_seed", type=int, default=42)
    p.add_argument("--split_seed", type=int, default=42)

    # Training options.
    p.add_argument("--use_early_stopping", type=str2bool, default=False)
    p.add_argument("--verbose", type=int, default=1)

    return p.parse_args()


def main():
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()
