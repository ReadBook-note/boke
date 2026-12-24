# exp1_configurable.py
# -*- coding: utf-8 -*-
"""
统一版 Exp1：模糊测试样本生成与 BTR 评价脚本。

功能：
    1. 读取 Exp2 生成的 selected_seeds_*.npz；
    2. 读取目标 RNN 模型与决策边界文件；
    3. 支持两类变异：
        - boundary_guided：决策边界引导变异，对应本文方法；
        - random：随机变异基线；
          其中 --pure_random True 表示严格纯随机变异：随机生成候选后随机接受。
    4. 输出 fuzzed_dataset.npz、metrics.json、metrics.txt；
    5. 统一计算 BTR、avg_min_dist、prox、Hdiv、seed_acc、fuzz_acc 等指标。

推荐实验组合：
    random_random:
        --seed_file selected_seeds_xxx_random_xxx.npz --mutation_mode random --pure_random True

    ga_random:
        --seed_file selected_seeds_xxx_ga_xxx.npz --mutation_mode random --pure_random True

    random_ours:
        --seed_file selected_seeds_xxx_random_xxx.npz --mutation_mode boundary_guided

    ours:
        --seed_file selected_seeds_xxx_ga_xxx.npz --mutation_mode boundary_guided

输出目录结构：
    Exp1/Results/
    └── mnist_lstm/
        └── 20260615_170000_ours/
            ├── fuzzed_dataset.npz
            ├── metrics.json
            └── metrics.txt

依赖：
    boundary_utils_configurable.py
"""

import argparse
import json
import os
import random
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

# -----------------------------
# NumPy >= 1.24 兼容旧别名
# -----------------------------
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

# 允许脚本放在项目根目录或 Exp1 子目录运行
THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent if THIS_DIR.name.lower() == "exp1" else THIS_DIR
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from boundary_utils_configurable import (  # noqa: E402
    canonical_dataset_name,
    canonical_rnn_type,
    clip_if_needed,
    compute_entropy_from_regions,
    extract_hidden_states,
    get_boundary_hidden_states,
    get_hidden_extractor,
    hidden_distance_matrix,
    infer_clip_range,
    load_latest_boundary,
    load_latest_model,
)


# =========================================================
# 一、基础工具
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


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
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


def normalize_array(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norm = float(np.linalg.norm(x.reshape(-1)))
    if norm < eps:
        return np.zeros_like(x, dtype=np.float32)
    return (x / norm).astype(np.float32)


def to_last_hidden_tensor(h: tf.Tensor) -> tf.Tensor:
    if len(h.shape) == 3:
        return h[:, -1, :]
    return h


def to_last_hidden_np(h: np.ndarray) -> np.ndarray:
    h = np.asarray(h)
    if h.ndim == 3:
        return h[:, -1, :]
    return h


def load_seed_file(seed_file: str) -> Dict:
    path = Path(seed_file)
    if not path.exists():
        raise FileNotFoundError(f"种子文件不存在: {seed_file}")

    data = np.load(path, allow_pickle=True)

    if "seeds" not in data or "labels" not in data:
        raise KeyError("seed_file 中至少需要包含 seeds 和 labels 两个字段")

    seeds = np.asarray(data["seeds"], dtype=np.float32)
    labels = np.asarray(data["labels"])
    if labels.ndim > 1:
        labels = np.argmax(labels, axis=1)
    labels = labels.astype(np.int64).reshape(-1)

    indices = np.asarray(data["indices"], dtype=np.int64) if "indices" in data else np.arange(len(seeds))

    meta_json = None
    if "meta_json" in data:
        try:
            meta_json = json.loads(str(data["meta_json"]))
        except Exception:
            meta_json = str(data["meta_json"])

    return {
        "seeds": seeds,
        "labels": labels,
        "indices": indices,
        "meta_json": meta_json,
    }


def infer_seed_mode(seed_file: str, explicit_seed_mode: Optional[str] = None) -> str:
    if explicit_seed_mode and explicit_seed_mode != "auto":
        return explicit_seed_mode

    name = Path(seed_file).name.lower()
    parent = Path(seed_file).parent.name.lower()

    text = f"{name} {parent}"
    if "_ga_" in text or text.endswith("_ga") or " ga" in text:
        return "ga"
    if "_random_" in text or text.endswith("_random") or " random" in text:
        return "random"

    return "unknown"


def infer_exp_mode(seed_mode: str, mutation_mode: str, explicit_exp_mode: Optional[str] = None) -> str:
    if explicit_exp_mode and explicit_exp_mode != "auto":
        return explicit_exp_mode

    if seed_mode == "ga" and mutation_mode == "boundary_guided":
        return "ours"
    if seed_mode == "random" and mutation_mode == "random":
        return "random_random"
    if seed_mode == "ga" and mutation_mode == "random":
        return "ga_random"
    if seed_mode == "random" and mutation_mode == "boundary_guided":
        return "random_ours"

    return f"{seed_mode}_{mutation_mode}"


def predict_labels(model: tf.keras.Model, x: np.ndarray, batch_size: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    probs = model.predict(x, batch_size=batch_size, verbose=0)
    pred = np.argmax(probs, axis=1).astype(np.int64)
    return pred, probs


# =========================================================
# 二、梯度与候选选择
# =========================================================

def confidence_gradient(
    model: tf.keras.Model,
    x: np.ndarray,
    class_id: int,
) -> np.ndarray:
    """
    计算当前预测类别置信度对输入的梯度。

    后续使用 -gradient 方向，即降低当前类别置信度。
    """
    x_var = tf.Variable(x[None].astype(np.float32))
    with tf.GradientTape() as tape:
        probs = model(x_var, training=False)
        loss = probs[:, int(class_id)]

    grad = tape.gradient(loss, x_var)
    if grad is None:
        return np.zeros_like(x, dtype=np.float32)
    return grad[0].numpy().astype(np.float32)


def hidden_distance_gradient(
    hidden_extractor: tf.keras.Model,
    x: np.ndarray,
    target_hidden: np.ndarray,
) -> np.ndarray:
    """
    计算 ||h(x)-h_b||^2 对输入的梯度。

    后续使用 -gradient 方向，即拉近当前样本与目标边界隐藏状态。
    """
    x_var = tf.Variable(x[None].astype(np.float32))
    target = tf.convert_to_tensor(target_hidden[None].astype(np.float32))

    with tf.GradientTape() as tape:
        h = hidden_extractor(x_var, training=False)
        h = to_last_hidden_tensor(h)
        loss = tf.reduce_mean(tf.square(h - target))

    grad = tape.gradient(loss, x_var)
    if grad is None:
        return np.zeros_like(x, dtype=np.float32)
    return grad[0].numpy().astype(np.float32)


def get_hidden_one(hidden_extractor: tf.keras.Model, x: np.ndarray) -> np.ndarray:
    h = hidden_extractor(x[None].astype(np.float32), training=False).numpy()
    h = to_last_hidden_np(h)
    return h[0].astype(np.float32)


def nearest_boundary_info(h: np.ndarray, H_boundary: np.ndarray, num_guidance: int) -> Tuple[np.ndarray, np.ndarray]:
    diff = H_boundary - h[None]
    dist = np.linalg.norm(diff, axis=1)
    k = min(int(num_guidance), len(dist))
    idx = np.argsort(dist)[:k]
    return idx.astype(np.int64), dist[idx].astype(np.float32)


def min_boundary_distance_for_batch(
    hidden_extractor: tf.keras.Model,
    candidates: np.ndarray,
    H_boundary: np.ndarray,
    batch_size: int = 256,
) -> np.ndarray:
    h = hidden_extractor.predict(candidates.astype(np.float32), batch_size=batch_size, verbose=0)
    h = to_last_hidden_np(h).astype(np.float32)
    dist = hidden_distance_matrix(h, H_boundary)
    return dist.min(axis=1).astype(np.float32)


def choose_candidate(
    model: tf.keras.Model,
    hidden_extractor: tf.keras.Model,
    candidates: np.ndarray,
    true_label: int,
    H_boundary: np.ndarray,
    strategy: str,
    batch_size: int,
) -> Tuple[np.ndarray, int, bool]:
    """
    返回:
        best_candidate, best_index, is_misclassified
    """
    probs = model.predict(candidates.astype(np.float32), batch_size=batch_size, verbose=0)
    preds = np.argmax(probs, axis=1).astype(np.int64)
    mis_flags = preds != int(true_label)

    if np.any(mis_flags):
        # 若已有错误样本，优先选择真类置信度最低的错误样本
        mis_idx = np.where(mis_flags)[0]
        true_conf = probs[mis_idx, int(true_label)]
        best_local = int(mis_idx[int(np.argmin(true_conf))])
        return candidates[best_local], best_local, True

    strategy = str(strategy).lower()

    if strategy == "random":
        best_idx = int(np.random.randint(0, len(candidates)))
    elif strategy == "confidence":
        true_conf = probs[:, int(true_label)]
        best_idx = int(np.argmin(true_conf))
    elif strategy == "boundary":
        d = min_boundary_distance_for_batch(
            hidden_extractor=hidden_extractor,
            candidates=candidates,
            H_boundary=H_boundary,
            batch_size=batch_size,
        )
        best_idx = int(np.argmin(d))
    else:
        raise ValueError(f"未知 candidate selection strategy: {strategy}")

    return candidates[best_idx], best_idx, False


# =========================================================
# 三、变异算子
# =========================================================

def mutate_random(
    x0: np.ndarray,
    true_label: int,
    model: tf.keras.Model,
    hidden_extractor: tf.keras.Model,
    H_boundary: np.ndarray,
    num_iter: int,
    num_candidates: int,
    base_epsilon: float,
    noise_scale: float,
    clip_min: Optional[float],
    clip_max: Optional[float],
    stop_on_misclassify: bool,
    random_select_by: str,
    pure_random: bool,
    min_change_thresh: float,
    batch_size: int,
) -> Dict:
    """
    随机变异基线。

    候选生成不使用决策边界或隐藏状态梯度；
    默认使用 confidence 从随机候选中挑选真类置信度最低的样本。
    """
    x_current = x0.astype(np.float32).copy()
    triggered = False
    iter_used = 0

    for it in range(1, int(num_iter) + 1):
        candidates = []
        for _ in range(int(num_candidates)):
            direction = normalize_array(np.random.normal(size=x_current.shape).astype(np.float32))
            noise = np.random.normal(scale=float(noise_scale), size=x_current.shape).astype(np.float32)
            cand = x_current + float(base_epsilon) * direction + noise
            cand = clip_if_needed(cand, clip_min=clip_min, clip_max=clip_max).astype(np.float32)
            candidates.append(cand)

        candidates = np.asarray(candidates, dtype=np.float32)

        if pure_random:
            # 纯随机变异：
            #   1. 不按置信度选择；
            #   2. 不按边界距离选择；
            #   3. 不优先选择已经误分类的候选；
            #   4. 只从候选集中随机接受一个样本。
            best_idx = int(np.random.randint(0, len(candidates)))
            best = candidates[best_idx].astype(np.float32)

            pred = model.predict(best[None].astype(np.float32), batch_size=1, verbose=0)
            pred_label = int(np.argmax(pred[0]))
            is_mis = pred_label != int(true_label)
        else:
            # 非纯随机模式：
            #   保留原来的“从随机候选中择优”逻辑。
            best, _, is_mis = choose_candidate(
                model=model,
                hidden_extractor=hidden_extractor,
                candidates=candidates,
                true_label=int(true_label),
                H_boundary=H_boundary,
                strategy=random_select_by,
                batch_size=batch_size,
            )

        change = float(np.linalg.norm((best - x_current).reshape(-1)))
        x_current = best.astype(np.float32)
        iter_used = it

        if is_mis:
            triggered = True
            if stop_on_misclassify:
                break

        if change < min_change_thresh:
            break

    return {
        "fuzzed": x_current.astype(np.float32),
        "triggered_during_generation": bool(triggered),
        "iter_used": int(iter_used),
    }


def mutate_boundary_guided(
    x0: np.ndarray,
    true_label: int,
    model: tf.keras.Model,
    hidden_extractor: tf.keras.Model,
    boundaries: np.ndarray,
    H_boundary: np.ndarray,
    num_iter: int,
    num_candidates: int,
    num_guidance: int,
    base_epsilon: float,
    noise_scale: float,
    gamma_hidden: float,
    geometry_weight: float,
    output_weight: float,
    hidden_weight: float,
    clip_min: Optional[float],
    clip_max: Optional[float],
    stop_on_misclassify: bool,
    min_change_thresh: float,
    batch_size: int,
) -> Dict:
    """
    决策边界引导变异。

    方向由三部分组成：
        1. 几何方向：x -> 最近边界样本；
        2. 输出梯度方向：降低当前预测类别置信度；
        3. 隐藏状态梯度方向：拉近当前隐藏状态与最近边界隐藏状态。
    """
    x_current = x0.astype(np.float32).copy()
    triggered = False
    iter_used = 0

    for it in range(1, int(num_iter) + 1):
        h_current = get_hidden_one(hidden_extractor, x_current)
        nearest_idx, _ = nearest_boundary_info(
            h=h_current,
            H_boundary=H_boundary,
            num_guidance=num_guidance,
        )

        target_boundary = np.mean(boundaries[nearest_idx], axis=0).astype(np.float32)
        target_hidden = np.mean(H_boundary[nearest_idx], axis=0).astype(np.float32)

        # 1. 几何方向：输入空间拉向近邻边界样本
        geometry_dir = normalize_array(target_boundary - x_current)

        # 2. 输出梯度方向：降低当前 argmax 类别置信度
        current_prob = model.predict(x_current[None].astype(np.float32), batch_size=1, verbose=0)
        current_class = int(np.argmax(current_prob[0]))
        grad_conf = confidence_gradient(model, x_current, current_class)
        output_dir = -normalize_array(grad_conf)

        # 3. 隐藏状态方向：减小 ||h(x)-h_b||^2
        grad_hidden = hidden_distance_gradient(hidden_extractor, x_current, target_hidden)
        hidden_dir = -normalize_array(grad_hidden)

        combined_dir = (
            float(geometry_weight) * geometry_dir
            + float(output_weight) * output_dir
            + float(gamma_hidden) * float(hidden_weight) * hidden_dir
        )
        combined_dir = normalize_array(combined_dir)

        candidates = []
        for _ in range(int(num_candidates)):
            noise = np.random.normal(scale=float(noise_scale), size=x_current.shape).astype(np.float32)
            cand = x_current + float(base_epsilon) * combined_dir + noise
            cand = clip_if_needed(cand, clip_min=clip_min, clip_max=clip_max).astype(np.float32)
            candidates.append(cand)

        candidates = np.asarray(candidates, dtype=np.float32)

        best, _, is_mis = choose_candidate(
            model=model,
            hidden_extractor=hidden_extractor,
            candidates=candidates,
            true_label=int(true_label),
            H_boundary=H_boundary,
            strategy="boundary",
            batch_size=batch_size,
        )

        change = float(np.linalg.norm((best - x_current).reshape(-1)))
        x_current = best.astype(np.float32)
        iter_used = it

        if is_mis:
            triggered = True
            if stop_on_misclassify:
                break

        if change < min_change_thresh:
            break

    return {
        "fuzzed": x_current.astype(np.float32),
        "triggered_during_generation": bool(triggered),
        "iter_used": int(iter_used),
    }


# =========================================================
# 四、评价指标
# =========================================================

def evaluate_boundary_metrics(
    model: tf.keras.Model,
    x: np.ndarray,
    H_boundary: np.ndarray,
    rnn_type: str,
    rnn_layer_name: Optional[str],
    batch_size: int,
    normalize_entropy: bool,
) -> Dict:
    H_x = extract_hidden_states(
        model=model,
        x_batch=x,
        rnn_type=rnn_type,
        rnn_layer_name=rnn_layer_name,
        batch_size=batch_size,
        verbose=0,
    )

    dist = hidden_distance_matrix(H_x, H_boundary)
    min_dist = dist.min(axis=1)
    region_id = dist.argmin(axis=1)

    avg_min_dist = float(np.mean(min_dist))
    prox = float(1.0 / (avg_min_dist + 1e-8))
    hdiv = float(
        compute_entropy_from_regions(
            selected_regions=region_id,
            num_regions=H_boundary.shape[0],
            normalize=normalize_entropy,
        )
    )

    return {
        "H": H_x.astype(np.float32),
        "min_dist": min_dist.astype(np.float32),
        "region_id": region_id.astype(np.int64),
        "avg_min_dist": avg_min_dist,
        "prox": prox,
        "Hdiv": hdiv,
    }


def run_exp1(args) -> Dict:
    run_start = time.perf_counter()
    args.dataset = canonical_dataset_name(args.dataset)
    args.rnn_type = canonical_rnn_type(args.rnn_type)

    set_global_seed(args.random_seed)

    seed_pack = load_seed_file(args.seed_file)
    seeds = seed_pack["seeds"]
    labels = seed_pack["labels"]
    seed_indices = seed_pack["indices"]

    if args.max_seeds is not None and args.max_seeds > 0:
        max_n = min(int(args.max_seeds), len(seeds))
        seeds = seeds[:max_n]
        labels = labels[:max_n]
        seed_indices = seed_indices[:max_n]

    print("🚀 Exp1: Fuzzing")
    print(f"📌 dataset={args.dataset}, rnn_type={args.rnn_type}, mutation_mode={args.mutation_mode}")
    print(f"✅ 种子加载完成: seeds={seeds.shape}, labels={labels.shape}")

    model = load_latest_model(
        dataset=args.dataset,
        rnn_type=args.rnn_type,
        model_dir=args.model_dir,
        model_path=args.model_path,
        compile_model=False,
    )

    boundary_data = load_latest_boundary(
        dataset=args.dataset,
        rnn_type=args.rnn_type,
        boundary_dir=args.boundary_dir,
        boundary_path=args.boundary_path,
    )

    boundaries = np.asarray(boundary_data["boundary"], dtype=np.float32)
    print(f"✅ 边界加载完成: boundary={boundaries.shape}")

    hidden_extractor = get_hidden_extractor(
        model=model,
        rnn_type=args.rnn_type,
        rnn_layer_name=args.rnn_layer_name,
    )

    H_boundary = get_boundary_hidden_states(
        model=model,
        boundary_data=boundary_data,
        rnn_type=args.rnn_type,
        rnn_layer_name=args.rnn_layer_name,
        batch_size=args.batch_size,
    ).astype(np.float32)

    print(f"✅ H_boundary={H_boundary.shape}")

    clip_min, clip_max = infer_clip_range(
        dataset=args.dataset,
        x_reference=seeds,
        clip_min=args.clip_min,
        clip_max=args.clip_max,
    )
    print(f"📎 clip_range=({clip_min}, {clip_max})")

    seed_mode = infer_seed_mode(args.seed_file, args.seed_mode)
    exp_mode = infer_exp_mode(seed_mode, args.mutation_mode, args.exp_mode)
    print(f"🧪 exp_mode={exp_mode}, seed_mode={seed_mode}")

    fuzzed_list = []
    triggered_list = []
    iter_used_list = []

    n = len(seeds)
    for i in range(n):
        x0 = seeds[i]
        y = int(labels[i])

        if args.mutation_mode == "random":
            result = mutate_random(
                x0=x0,
                true_label=y,
                model=model,
                hidden_extractor=hidden_extractor,
                H_boundary=H_boundary,
                num_iter=args.num_iter,
                num_candidates=args.num_candidates,
                base_epsilon=args.base_epsilon,
                noise_scale=args.noise_scale,
                clip_min=clip_min,
                clip_max=clip_max,
                stop_on_misclassify=args.stop_on_misclassify,
                random_select_by=args.random_select_by,
                pure_random=args.pure_random,
                min_change_thresh=args.min_change_thresh,
                batch_size=args.batch_size,
            )
        elif args.mutation_mode == "boundary_guided":
            result = mutate_boundary_guided(
                x0=x0,
                true_label=y,
                model=model,
                hidden_extractor=hidden_extractor,
                boundaries=boundaries,
                H_boundary=H_boundary,
                num_iter=args.num_iter,
                num_candidates=args.num_candidates,
                num_guidance=args.num_guidance,
                base_epsilon=args.base_epsilon,
                noise_scale=args.noise_scale,
                gamma_hidden=args.gamma_hidden,
                geometry_weight=args.geometry_weight,
                output_weight=args.output_weight,
                hidden_weight=args.hidden_weight,
                clip_min=clip_min,
                clip_max=clip_max,
                stop_on_misclassify=args.stop_on_misclassify,
                min_change_thresh=args.min_change_thresh,
                batch_size=args.batch_size,
            )
        else:
            raise ValueError(f"未知 mutation_mode={args.mutation_mode}")

        fuzzed_list.append(result["fuzzed"])
        triggered_list.append(bool(result["triggered_during_generation"]))
        iter_used_list.append(int(result["iter_used"]))

        if (i + 1) % args.print_every == 0 or (i + 1) == n:
            print(f"进度: {i + 1}/{n}")

    fuzzed = np.asarray(fuzzed_list, dtype=np.float32)
    triggered = np.asarray(triggered_list, dtype=np.bool_)
    iter_used = np.asarray(iter_used_list, dtype=np.int64)

    seed_pred, seed_prob = predict_labels(model, seeds, batch_size=args.batch_size)
    fuzz_pred, fuzz_prob = predict_labels(model, fuzzed, batch_size=args.batch_size)

    seed_accuracy = float(np.mean(seed_pred == labels))
    fuzz_accuracy = float(np.mean(fuzz_pred == labels))
    error_flags = fuzz_pred != labels
    num_errors = int(np.sum(error_flags))
    btr = float(num_errors / max(1, len(fuzzed)))

    print("📏 计算变异样本边界指标...")
    fuzz_metrics = evaluate_boundary_metrics(
        model=model,
        x=fuzzed,
        H_boundary=H_boundary,
        rnn_type=args.rnn_type,
        rnn_layer_name=args.rnn_layer_name,
        batch_size=args.batch_size,
        normalize_entropy=args.normalize_entropy,
    )

    seed_metrics = evaluate_boundary_metrics(
        model=model,
        x=seeds,
        H_boundary=H_boundary,
        rnn_type=args.rnn_type,
        rnn_layer_name=args.rnn_layer_name,
        batch_size=args.batch_size,
        normalize_entropy=args.normalize_entropy,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    meta = {
        "timestamp": timestamp,
        "dataset": args.dataset,
        "rnn_type": args.rnn_type,
        "exp_mode": exp_mode,
        "seed_mode": seed_mode,
        "mutation_mode": args.mutation_mode,
        "model_path": str(args.model_path) if args.model_path else None,
        "boundary_path": str(args.boundary_path) if args.boundary_path else None,
        "seed_file": str(args.seed_file),
        "num_seeds": int(len(seeds)),
        "num_fuzzed": int(len(fuzzed)),
        "num_boundaries": int(len(boundaries)),
        "seed_accuracy": seed_accuracy,
        "fuzz_accuracy": fuzz_accuracy,
        "num_errors": num_errors,
        "BTR": btr,
        "avg_min_dist": float(fuzz_metrics["avg_min_dist"]),
        "prox": float(fuzz_metrics["prox"]),
        "Hdiv": float(fuzz_metrics["Hdiv"]),
        "seed_avg_min_dist": float(seed_metrics["avg_min_dist"]),
        "seed_prox": float(seed_metrics["prox"]),
        "seed_Hdiv": float(seed_metrics["Hdiv"]),
        "num_triggered_during_generation": int(np.sum(triggered)),
        "avg_iter_used": float(np.mean(iter_used)),
        "params": {
            "num_iter": int(args.num_iter),
            "num_candidates": int(args.num_candidates),
            "num_guidance": int(args.num_guidance),
            "base_epsilon": float(args.base_epsilon),
            "noise_scale": float(args.noise_scale),
            "gamma_hidden": float(args.gamma_hidden),
            "geometry_weight": float(args.geometry_weight),
            "output_weight": float(args.output_weight),
            "hidden_weight": float(args.hidden_weight),
            "stop_on_misclassify": bool(args.stop_on_misclassify),
            "min_change_thresh": float(args.min_change_thresh),
            "random_select_by": args.random_select_by,
            "pure_random": bool(args.pure_random),
            "clip_min": clip_min,
            "clip_max": clip_max,
            "random_seed": int(args.random_seed),
            "normalize_entropy": bool(args.normalize_entropy),
        },
    }

    meta["mutation_pipeline_seconds"] = float(time.perf_counter() - run_start)
    return {
        "origs": seeds.astype(np.float32),
        "fuzzed": fuzzed.astype(np.float32),
        "labels": labels.astype(np.int64),
        "seed_indices": seed_indices.astype(np.int64),
        "seed_pred": seed_pred.astype(np.int64),
        "fuzz_pred": fuzz_pred.astype(np.int64),
        "triggered": triggered.astype(np.bool_),
        "iter_used": iter_used.astype(np.int64),
        "error_flags": error_flags.astype(np.bool_),
        "fuzz_min_dist": fuzz_metrics["min_dist"].astype(np.float32),
        "fuzz_region_id": fuzz_metrics["region_id"].astype(np.int64),
        "seed_min_dist": seed_metrics["min_dist"].astype(np.float32),
        "seed_region_id": seed_metrics["region_id"].astype(np.int64),
        "meta": meta,
    }


# =========================================================
# 五、保存输出
# =========================================================

def save_outputs(result: Dict, args) -> Tuple[Path, Path, Path]:
    meta = result["meta"]
    dataset = meta["dataset"]
    rnn_type = meta["rnn_type"]
    exp_mode = meta["exp_mode"]
    timestamp = meta["timestamp"]

    root_dir = Path(args.out_dir)
    model_dir = root_dir / f"{dataset}_{rnn_type}"
    run_dir = model_dir / f"{timestamp}_{exp_mode}"
    run_dir.mkdir(parents=True, exist_ok=True)

    fuzz_path = run_dir / "fuzzed_dataset.npz"
    metrics_json_path = run_dir / "metrics.json"
    metrics_txt_path = run_dir / "metrics.txt"

    meta["output_root_dir"] = str(root_dir)
    meta["model_group_dir"] = str(model_dir)
    meta["run_dir"] = str(run_dir)
    meta["fuzz_path"] = str(fuzz_path)
    meta["metrics_json_path"] = str(metrics_json_path)
    meta["metrics_txt_path"] = str(metrics_txt_path)

    meta_json = json.dumps(to_jsonable(meta), ensure_ascii=False, indent=2)

    np.savez_compressed(
        fuzz_path,
        origs=result["origs"],
        fuzzed=result["fuzzed"],
        labels=result["labels"],
        seed_indices=result["seed_indices"],
        seed_pred=result["seed_pred"],
        fuzz_pred=result["fuzz_pred"],
        triggered=result["triggered"],
        iter_used=result["iter_used"],
        error_flags=result["error_flags"],
        fuzz_min_dist=result["fuzz_min_dist"],
        fuzz_region_id=result["fuzz_region_id"],
        seed_min_dist=result["seed_min_dist"],
        seed_region_id=result["seed_region_id"],
        meta_json=np.array(meta_json),
    )

    with open(metrics_json_path, "w", encoding="utf-8") as f:
        f.write(meta_json)

    with open(metrics_txt_path, "w", encoding="utf-8") as f:
        f.write("Exp1 模糊测试实验结果\n")
        f.write("=" * 60 + "\n")
        f.write(f"运行目录: {run_dir}\n")
        f.write(f"数据集: {dataset}\n")
        f.write(f"模型类型: {rnn_type}\n")
        f.write(f"实验模式: {exp_mode}\n")
        f.write(f"种子模式: {meta['seed_mode']}\n")
        f.write(f"变异模式: {meta['mutation_mode']}\n")
        f.write(f"种子文件: {meta['seed_file']}\n")
        f.write(f"模型文件: {meta['model_path']}\n")
        f.write(f"边界文件: {meta['boundary_path']}\n")
        f.write("\n[核心指标]\n")
        f.write(f"num_seeds: {meta['num_seeds']}\n")
        f.write(f"num_fuzzed: {meta['num_fuzzed']}\n")
        f.write(f"seed_accuracy: {meta['seed_accuracy']:.6f}\n")
        f.write(f"fuzz_accuracy: {meta['fuzz_accuracy']:.6f}\n")
        f.write(f"num_errors: {meta['num_errors']}\n")
        f.write(f"BTR: {meta['BTR']:.6f}\n")
        f.write(f"avg_min_dist: {meta['avg_min_dist']:.6f}\n")
        f.write(f"prox: {meta['prox']:.6f}\n")
        f.write(f"Hdiv: {meta['Hdiv']:.6f}\n")
        f.write(f"num_triggered_during_generation: {meta['num_triggered_during_generation']}\n")
        f.write(f"avg_iter_used: {meta['avg_iter_used']:.6f}\n")
        f.write("\n[种子初始边界指标]\n")
        f.write(f"seed_avg_min_dist: {meta['seed_avg_min_dist']:.6f}\n")
        f.write(f"seed_prox: {meta['seed_prox']:.6f}\n")
        f.write(f"seed_Hdiv: {meta['seed_Hdiv']:.6f}\n")
        f.write("\n[参数]\n")
        for k, v in meta["params"].items():
            f.write(f"{k}: {v}\n")

    return fuzz_path, metrics_json_path, metrics_txt_path


# =========================================================
# 六、命令行参数
# =========================================================

def parse_args():
    parser = argparse.ArgumentParser(description="统一版 Exp1：模糊测试样本生成与 BTR 评价")

    parser.add_argument("--dataset", type=str, required=True,
                        help="mnist / fashion_mnist / ecg5000")
    parser.add_argument("--rnn_type", type=str, required=True,
                        choices=["lstm", "gru", "simple_rnn"])

    parser.add_argument("--model_dir", type=str, default="generated_boundaries")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--rnn_layer_name", type=str, default=None)

    parser.add_argument("--boundary_dir", type=str, default="generated_boundaries")
    parser.add_argument("--boundary_path", type=str, default=None)

    parser.add_argument("--seed_file", type=str, required=True,
                        help="Exp2 输出的 selected_seeds_*.npz")
    parser.add_argument("--seed_mode", type=str, default="auto",
                        choices=["auto", "random", "ga", "unknown"])
    parser.add_argument("--exp_mode", type=str, default="auto",
                        help="auto / ours / random_random / ga_random / random_ours / 自定义名称")

    parser.add_argument("--mutation_mode", type=str, required=True,
                        choices=["boundary_guided", "random"],
                        help="boundary_guided 对应本文方法；random 对应随机变异基线")

    parser.add_argument("--num_iter", type=int, default=10)
    parser.add_argument("--num_candidates", type=int, default=3)
    parser.add_argument("--num_guidance", type=int, default=3)
    parser.add_argument("--base_epsilon", type=float, default=0.1)
    parser.add_argument("--noise_scale", type=float, default=0.05)
    parser.add_argument("--gamma_hidden", type=float, default=0.2)
    parser.add_argument("--geometry_weight", type=float, default=1.0)
    parser.add_argument("--output_weight", type=float, default=1.0)
    parser.add_argument("--hidden_weight", type=float, default=1.0)
    parser.add_argument("--min_change_thresh", type=float, default=1e-3)
    parser.add_argument("--stop_on_misclassify", type=str2bool, default=True)

    parser.add_argument("--random_select_by", type=str, default="confidence",
                        choices=["random", "confidence", "boundary"],
                        help="random 变异的候选选择策略；pure_random=True 时该参数不生效")
    parser.add_argument("--pure_random", type=str2bool, default=False,
                        help="是否启用纯随机变异。True 时：随机生成候选后随机接受，不按置信度、边界距离或误分类优先规则选择。")

    parser.add_argument("--clip_min", type=float, default=None)
    parser.add_argument("--clip_max", type=float, default=None)

    parser.add_argument("--normalize_entropy", type=str2bool, default=True)
    parser.add_argument("--out_dir", type=str, default="Exp1/Results")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--random_seed", type=int, default=42)
    parser.add_argument("--max_seeds", type=int, default=None,
                        help="调试用；正式实验不要设置")
    parser.add_argument("--print_every", type=int, default=50)

    return parser.parse_args()


def main():
    args = parse_args()
    result = run_exp1(args)
    fuzz_path, metrics_json_path, metrics_txt_path = save_outputs(result, args)

    meta = result["meta"]

    print("\n✅ Exp1 模糊测试完成")
    print(f"📁 运行目录: {Path(fuzz_path).parent}")
    print(f"💾 变异数据: {fuzz_path}")
    print(f"📄 指标 JSON: {metrics_json_path}")
    print(f"🧾 指标 TXT: {metrics_txt_path}")
    print("📊 核心指标:")
    print(f"   mode          = {meta['exp_mode']}")
    print(f"   seed_acc      = {meta['seed_accuracy']:.6f}")
    print(f"   fuzz_acc      = {meta['fuzz_accuracy']:.6f}")
    print(f"   num_errors    = {meta['num_errors']}")
    print(f"   BTR           = {meta['BTR']:.6f}")
    print(f"   avg_min_dist  = {meta['avg_min_dist']:.6f}")
    print(f"   prox          = {meta['prox']:.6f}")
    print(f"   Hdiv          = {meta['Hdiv']:.6f}")
    print(f"   avg_iter_used = {meta['avg_iter_used']:.6f}")


if __name__ == "__main__":
    main()
