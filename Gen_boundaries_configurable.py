# Gen_boundaries_configurable.py
# -*- coding: utf-8 -*-
"""
统一版决策边界构造脚本：支持 MNIST / Fashion-MNIST / ECG5000 / 自定义预处理数据，
并支持 LSTM / GRU / SimpleRNN 模型。

建议保存位置：
    项目根目录/Gen_boundaries_configurable.py

依赖文件：
    boundary_utils_configurable.py
    train_model_configurable.py 生成的模型与 prepared_data

典型运行命令：
    # MNIST + LSTM
    python Gen_boundaries_configurable.py --dataset mnist --rnn_type lstm

    # Fashion-MNIST + GRU
    python Gen_boundaries_configurable.py --dataset fashion_mnist --rnn_type gru

    # ECG5000 + LSTM
    python Gen_boundaries_configurable.py --dataset ecg5000 --rnn_type lstm --fgsm_eps 0.05

    # 指定模型路径
    python Gen_boundaries_configurable.py --dataset mnist --rnn_type gru \
        --model_path generated_boundaries/trained_mnist_gru_model_20260615_120000.h5

    # 指定训练数据
    python Gen_boundaries_configurable.py --dataset ecg5000 --rnn_type lstm \
        --train_data_path prepared_data/ecg5000/ecg5000_train_images.npy \
        --train_labels_path prepared_data/ecg5000/ecg5000_train_labels.npy

输出文件：
    generated_boundaries/boundaries_{dataset}_{rnn_type}_{timestamp}.npz

输出字段：
    original:
        原始基准样本 xi
    boundary:
        决策边界实例 b
    adversarial:
        成功跨类别的目标对抗样本 xj
    label_i:
        原始类别
    label_j:
        目标类别
    alpha:
        b = (1-alpha) * xi + alpha * xj
    boundary_hiddens:
        h(b)，RNN 隐藏状态表示
    pred_original:
        模型对 xi 的预测概率
    pred_adv:
        模型对 xj 的预测概率
    pred_boundary:
        模型对 b 的预测概率
    boundary_conf_diff:
        |p_i(b) - p_j(b)|
    meta_json:
        参数与统计信息
"""

import argparse
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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

# 允许脚本在 Exp 子目录或项目根目录下运行
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from boundary_utils_configurable import (  # noqa: E402
    canonical_dataset_name,
    canonical_rnn_type,
    clip_if_needed,
    extract_hidden_states,
    get_hidden_extractor,
    infer_clip_range,
    load_latest_model,
    load_prepared_data,
    make_boundary_filename,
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


def load_training_data(args) -> Tuple[np.ndarray, np.ndarray]:
    """
    加载用于构造边界的训练数据。

    优先级：
        1. 若提供 --train_data_path 和 --train_labels_path，则直接读取；
        2. 否则读取 train_model_configurable.py 导出的 prepared_data；
        3. 找不到则报错，提示先训练模型并导出预处理数据。
    """
    if args.train_data_path and args.train_labels_path:
        x_path = Path(args.train_data_path)
        y_path = Path(args.train_labels_path)
        if not x_path.exists():
            raise FileNotFoundError(f"找不到训练数据文件: {x_path}")
        if not y_path.exists():
            raise FileNotFoundError(f"找不到训练标签文件: {y_path}")
        x_train = np.load(x_path).astype(np.float32)
        y_train = np.load(y_path).astype(np.int64).reshape(-1)
        print(f"✅ 加载指定训练数据: {x_path}")
        print(f"✅ 加载指定训练标签: {y_path}")
        return x_train, y_train

    x_train, y_train = load_prepared_data(
        dataset=args.dataset,
        prepared_data_dir=args.prepared_data_dir,
        split="train",
    )
    print(f"✅ 加载 prepared_data 训练数据: {x_train.shape}, labels={y_train.shape}")
    return x_train, y_train


def infer_num_classes(model: tf.keras.Model, y_train: np.ndarray, user_num_classes: Optional[int]) -> int:
    """
    推断类别数：
        1. 用户指定 --num_classes；
        2. 模型输出维度；
        3. 标签最大值 + 1。
    """
    if user_num_classes is not None:
        return int(user_num_classes)

    try:
        out_dim = int(model.output_shape[-1])
        if out_dim > 1:
            return out_dim
    except Exception:
        pass

    return int(np.max(y_train)) + 1


def sample_base_indices(
    x_train: np.ndarray,
    y_train: np.ndarray,
    model: tf.keras.Model,
    num_seeds: int,
    seed: int,
    only_correct: bool = True,
    batch_size: int = 256,
) -> np.ndarray:
    """
    从训练集中抽取用于构造边界的基准样本。

    only_correct=True 时，只从模型当前能够正确分类的训练样本中抽取，
    这样 xi 一端更稳定，二分搜索的边界语义更清晰。
    """
    rng = np.random.default_rng(seed)

    if not only_correct:
        if num_seeds > len(x_train):
            raise ValueError(f"num_seeds={num_seeds} 大于训练集大小 {len(x_train)}")
        return rng.choice(len(x_train), size=num_seeds, replace=False)

    print("🔍 正在筛选模型正确分类的训练样本...")
    preds = model.predict(x_train, batch_size=batch_size, verbose=0)
    pred_labels = np.argmax(preds, axis=1).astype(np.int64)
    correct_indices = np.where(pred_labels == y_train)[0]

    if len(correct_indices) == 0:
        raise RuntimeError("模型在训练数据上没有正确分类样本，无法构造边界。")

    if num_seeds > len(correct_indices):
        print(
            f"⚠️ num_seeds={num_seeds} 大于正确分类样本数 {len(correct_indices)}，"
            f"将使用全部正确分类样本。"
        )
        num_seeds = len(correct_indices)

    selected = rng.choice(correct_indices, size=num_seeds, replace=False)
    return selected.astype(np.int64)


# =========================================================
# 二、定向 FGSM 与二分搜索
# =========================================================

def targeted_fgsm(
    model: tf.keras.Model,
    x: np.ndarray,
    target_label: int,
    num_classes: int,
    eps: float,
    steps: int = 1,
    clip_min: Optional[float] = 0.0,
    clip_max: Optional[float] = 1.0,
) -> np.ndarray:
    """
    定向 FGSM / 迭代定向 FGSM。

    目标：
        让样本向 target_label 类别移动。

    实现：
        最大化 -CE(target, model(x))，等价于最小化目标类别交叉熵。
        每步沿梯度符号方向更新，并将总扰动限制在 L_inf eps 内。

    参数：
        x:
            单个样本，形状为 (T, D) 或模型接受的单样本形状。
        target_label:
            目标类别 j。
        eps:
            最大 L_inf 扰动半径。
        steps:
            迭代步数。steps=1 时等价于普通 FGSM。
        clip_min / clip_max:
            MNIST/Fashion 默认 [0,1]；ECG5000 默认可为 None，不裁剪。
    """
    if steps <= 0:
        raise ValueError("fgsm_steps 必须 >= 1")

    x0 = tf.convert_to_tensor(x[None], dtype=tf.float32)
    x_adv = tf.identity(x0)

    target_onehot = tf.one_hot([target_label], depth=num_classes)
    step_eps = float(eps) / float(steps)

    for _ in range(steps):
        with tf.GradientTape() as tape:
            tape.watch(x_adv)
            preds = model(x_adv, training=False)
            ce = tf.keras.losses.categorical_crossentropy(target_onehot, preds)
            loss = -tf.reduce_mean(ce)

        grad = tape.gradient(loss, x_adv)
        if grad is None:
            raise RuntimeError("targeted_fgsm 中梯度为 None，请检查模型输入是否可导。")

        x_adv = x_adv + step_eps * tf.sign(grad)

        # 限制总扰动不超过 eps
        delta = tf.clip_by_value(x_adv - x0, -eps, eps)
        x_adv = x0 + delta

        # 根据数据集选择是否裁剪取值范围
        if clip_min is not None or clip_max is not None:
            lower = -np.inf if clip_min is None else float(clip_min)
            upper = np.inf if clip_max is None else float(clip_max)
            x_adv = tf.clip_by_value(x_adv, lower, upper)

    return x_adv.numpy()[0].astype(np.float32)


def binary_search_boundary(
    model: tf.keras.Model,
    x_i: np.ndarray,
    x_j: np.ndarray,
    label_i: int,
    label_j: int,
    beta: float = 0.01,
    steps: int = 20,
    strict_beta: bool = True,
) -> Optional[Tuple[np.ndarray, float, np.ndarray, float]]:
    """
    在 xi 与 xj 的线性插值路径上二分搜索决策边界实例。

    边界条件：
        |p_i(b) - p_j(b)| < beta

    返回：
        (x_boundary, alpha, pred_boundary, conf_diff)

    其中：
        x_boundary = (1-alpha) * x_i + alpha * x_j
        conf_diff = |p_i(x_boundary) - p_j(x_boundary)|

    strict_beta:
        True:
            只有满足 conf_diff < beta 才返回；
        False:
            即使没有达到 beta，也返回 steps 内最接近 p_i=p_j 的点。
            该选项适合边界数量不足时做实验排查，但论文正式实验建议 True。
    """
    low, high = 0.0, 1.0
    best_x = None
    best_alpha = None
    best_pred = None
    best_diff = np.inf

    for _ in range(steps):
        mid = (low + high) / 2.0
        x_mid = ((1.0 - mid) * x_i + mid * x_j).astype(np.float32)
        pred = model.predict(x_mid[None], verbose=0)[0]
        diff = float(abs(pred[label_i] - pred[label_j]))

        if diff < best_diff:
            best_diff = diff
            best_x = x_mid
            best_alpha = mid
            best_pred = pred

        if diff < beta:
            return x_mid, mid, pred.astype(np.float32), diff

        # 判断 mid 更靠近哪一侧。
        # 如果原类别概率仍高于目标类别，说明仍在 i 侧，需要向 j 端推进。
        if pred[label_i] >= pred[label_j]:
            low = mid
        else:
            high = mid

    if strict_beta:
        return None

    if best_x is None:
        return None

    return best_x, float(best_alpha), np.asarray(best_pred, dtype=np.float32), float(best_diff)


def build_target_classes(
    label_i: int,
    num_classes: int,
    max_targets_per_seed: Optional[int],
    rng: np.random.Generator,
) -> List[int]:
    """
    生成某个基准样本对应的目标类别列表。

    默认遍历除原类别外的全部类别；
    若设置 max_targets_per_seed，则随机抽取指定数量目标类别。
    """
    targets = [c for c in range(num_classes) if c != label_i]

    if max_targets_per_seed is not None and max_targets_per_seed > 0:
        k = min(int(max_targets_per_seed), len(targets))
        targets = rng.choice(targets, size=k, replace=False).astype(int).tolist()

    return targets


# =========================================================
# 三、主边界构造流程
# =========================================================

def construct_boundaries(args) -> Dict[str, np.ndarray]:
    """
    执行决策边界构造，返回待保存的数组字典。
    """
    dataset = canonical_dataset_name(args.dataset)
    rnn_type = canonical_rnn_type(args.rnn_type)
    args.dataset = dataset
    args.rnn_type = rnn_type

    set_global_seed(args.random_seed)

    model = load_latest_model(
        dataset=dataset,
        rnn_type=rnn_type,
        model_dir=args.model_dir,
        model_path=args.model_path,
        compile_model=False,
    )

    # 提前验证隐藏状态提取器是否可用。
    hidden_extractor = get_hidden_extractor(
        model,
        rnn_type=rnn_type,
        rnn_layer_name=args.rnn_layer_name,
    )
    print(f"✅ 隐藏状态提取器已创建: {hidden_extractor.name}")

    x_train, y_train = load_training_data(args)
    x_train = x_train.astype(np.float32)
    y_train = y_train.astype(np.int64).reshape(-1)

    if len(x_train) != len(y_train):
        raise ValueError(f"x_train 与 y_train 数量不一致: {len(x_train)} vs {len(y_train)}")

    num_classes = infer_num_classes(model, y_train, args.num_classes)

    clip_min, clip_max = infer_clip_range(
        dataset=dataset,
        x_reference=x_train,
        clip_min=args.clip_min,
        clip_max=args.clip_max,
    )

    print("📌 边界构造配置")
    print(f"   dataset={dataset}")
    print(f"   rnn_type={rnn_type}")
    print(f"   num_classes={num_classes}")
    print(f"   x_train={x_train.shape}")
    print(f"   fgsm_eps={args.fgsm_eps}, fgsm_steps={args.fgsm_steps}")
    print(f"   beta={args.beta}, binary_steps={args.binary_steps}, strict_beta={args.strict_beta}")
    print(f"   clip_min={clip_min}, clip_max={clip_max}")

    base_indices = sample_base_indices(
        x_train=x_train,
        y_train=y_train,
        model=model,
        num_seeds=args.num_seeds,
        seed=args.random_seed,
        only_correct=args.only_correct,
        batch_size=args.batch_size,
    )

    rng = np.random.default_rng(args.random_seed)

    originals = []
    adversarials = []
    boundaries = []
    label_is = []
    label_js = []
    alphas = []
    pred_originals = []
    pred_advs = []
    pred_boundaries = []
    boundary_conf_diffs = []
    base_train_indices = []

    stats = {
        "num_base_indices": int(len(base_indices)),
        "num_attempts": 0,
        "num_adv_success": 0,
        "num_boundary_success": 0,
        "num_skipped_adv_fail": 0,
        "num_skipped_boundary_fail": 0,
        "num_skipped_wrong_base_pred": 0,
    }

    print(f"🔍 开始构造决策边界：基准样本数={len(base_indices)}")

    for local_idx, train_idx in enumerate(base_indices):
        x_i = x_train[train_idx]
        label_i = int(y_train[train_idx])

        pred_i = model.predict(x_i[None], verbose=0)[0].astype(np.float32)
        pred_i_label = int(np.argmax(pred_i))

        if args.only_correct and pred_i_label != label_i:
            stats["num_skipped_wrong_base_pred"] += 1
            continue

        target_classes = build_target_classes(
            label_i=label_i,
            num_classes=num_classes,
            max_targets_per_seed=args.max_targets_per_seed,
            rng=rng,
        )

        found_for_seed = 0

        for label_j in target_classes:
            stats["num_attempts"] += 1

            x_adv = targeted_fgsm(
                model=model,
                x=x_i,
                target_label=label_j,
                num_classes=num_classes,
                eps=args.fgsm_eps,
                steps=args.fgsm_steps,
                clip_min=clip_min,
                clip_max=clip_max,
            )

            pred_adv = model.predict(x_adv[None], verbose=0)[0].astype(np.float32)
            pred_adv_label = int(np.argmax(pred_adv))

            # 为保证 xi -> xj 跨越到目标类别区域，默认要求预测为 label_j。
            # 如果希望放宽为“只要不是原类别即可”，可设置 --require_target_success False。
            if args.require_target_success:
                adv_success = pred_adv_label == label_j
            else:
                adv_success = pred_adv_label != label_i

            if not adv_success:
                stats["num_skipped_adv_fail"] += 1
                continue

            stats["num_adv_success"] += 1

            result = binary_search_boundary(
                model=model,
                x_i=x_i,
                x_j=x_adv,
                label_i=label_i,
                label_j=label_j,
                beta=args.beta,
                steps=args.binary_steps,
                strict_beta=args.strict_beta,
            )

            if result is None:
                stats["num_skipped_boundary_fail"] += 1
                continue

            x_boundary, alpha, pred_boundary, conf_diff = result

            originals.append(x_i.astype(np.float32))
            adversarials.append(x_adv.astype(np.float32))
            boundaries.append(x_boundary.astype(np.float32))
            label_is.append(label_i)
            label_js.append(int(label_j))
            alphas.append(float(alpha))
            pred_originals.append(pred_i)
            pred_advs.append(pred_adv)
            pred_boundaries.append(pred_boundary.astype(np.float32))
            boundary_conf_diffs.append(float(conf_diff))
            base_train_indices.append(int(train_idx))

            stats["num_boundary_success"] += 1
            found_for_seed += 1

            if args.max_boundaries is not None and len(boundaries) >= args.max_boundaries:
                break

        if (local_idx + 1) % args.print_every == 0 or local_idx == 0:
            print(
                f"  [{local_idx + 1}/{len(base_indices)}] "
                f"当前边界数={len(boundaries)}, "
                f"adv_success={stats['num_adv_success']}, "
                f"boundary_fail={stats['num_skipped_boundary_fail']}"
            )

        if args.stop_after_first_boundary_per_seed and found_for_seed > 0:
            pass

        if args.max_boundaries is not None and len(boundaries) >= args.max_boundaries:
            print(f"✅ 已达到 max_boundaries={args.max_boundaries}，提前停止。")
            break

    if len(boundaries) == 0:
        raise RuntimeError(
            "❌ 未生成任何边界实例。可尝试：\n"
            "1. 增大 --fgsm_eps；\n"
            "2. 增大 --fgsm_steps；\n"
            "3. 设置 --strict_beta False；\n"
            "4. 增大 --num_seeds；\n"
            "5. 对 ECG5000 检查 normalization 与 clip 设置。"
        )

    originals = np.asarray(originals, dtype=np.float32)
    adversarials = np.asarray(adversarials, dtype=np.float32)
    boundaries = np.asarray(boundaries, dtype=np.float32)
    label_is = np.asarray(label_is, dtype=np.int64)
    label_js = np.asarray(label_js, dtype=np.int64)
    alphas = np.asarray(alphas, dtype=np.float32)
    pred_originals = np.asarray(pred_originals, dtype=np.float32)
    pred_advs = np.asarray(pred_advs, dtype=np.float32)
    pred_boundaries = np.asarray(pred_boundaries, dtype=np.float32)
    boundary_conf_diffs = np.asarray(boundary_conf_diffs, dtype=np.float32)
    base_train_indices = np.asarray(base_train_indices, dtype=np.int64)

    print(f"\n✨ 共生成 {len(boundaries)} 个决策边界实例，开始提取隐藏状态 h(b)...")

    boundary_hiddens = extract_hidden_states(
        model=model,
        x_batch=boundaries,
        rnn_type=rnn_type,
        rnn_layer_name=args.rnn_layer_name,
        batch_size=args.batch_size,
        verbose=0,
    )

    stats["num_boundary_success"] = int(len(boundaries))
    stats["boundary_conf_diff_mean"] = float(np.mean(boundary_conf_diffs))
    stats["boundary_conf_diff_min"] = float(np.min(boundary_conf_diffs))
    stats["boundary_conf_diff_max"] = float(np.max(boundary_conf_diffs))
    stats["alpha_mean"] = float(np.mean(alphas))
    stats["alpha_min"] = float(np.min(alphas))
    stats["alpha_max"] = float(np.max(alphas))

    meta = {
        "dataset": dataset,
        "rnn_type": rnn_type,
        "model_path": str(args.model_path) if args.model_path else None,
        "model_dir": str(args.model_dir),
        "prepared_data_dir": str(args.prepared_data_dir),
        "train_data_path": str(args.train_data_path) if args.train_data_path else None,
        "train_labels_path": str(args.train_labels_path) if args.train_labels_path else None,
        "num_classes": int(num_classes),
        "num_seeds": int(args.num_seeds),
        "max_targets_per_seed": args.max_targets_per_seed,
        "max_boundaries": args.max_boundaries,
        "fgsm_eps": float(args.fgsm_eps),
        "fgsm_steps": int(args.fgsm_steps),
        "beta": float(args.beta),
        "binary_steps": int(args.binary_steps),
        "strict_beta": bool(args.strict_beta),
        "only_correct": bool(args.only_correct),
        "require_target_success": bool(args.require_target_success),
        "clip_min": None if clip_min is None else float(clip_min),
        "clip_max": None if clip_max is None else float(clip_max),
        "random_seed": int(args.random_seed),
        "rnn_layer_name": args.rnn_layer_name,
        "input_shape": list(x_train.shape[1:]),
        "hidden_shape": list(boundary_hiddens.shape[1:]),
        "stats": stats,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    return {
        "original": originals,
        "boundary": boundaries,
        "adversarial": adversarials,
        "label_i": label_is,
        "label_j": label_js,
        "alpha": alphas,
        "pred_original": pred_originals,
        "pred_adv": pred_advs,
        "pred_boundary": pred_boundaries,
        "boundary_conf_diff": boundary_conf_diffs,
        "boundary_hiddens": boundary_hiddens.astype(np.float32),
        "base_train_indices": base_train_indices,
        "meta_json": np.array(json.dumps(meta, ensure_ascii=False, indent=2)),
    }


def save_boundaries(result: Dict[str, np.ndarray], args) -> Path:
    """
    保存边界构造结果。
    """
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_name:
        filename = args.output_name
        if not filename.endswith(".npz"):
            filename += ".npz"
    else:
        filename = make_boundary_filename(args.dataset, args.rnn_type, timestamp)

    out_path = out_dir / filename

    np.savez_compressed(out_path, **result)
    return out_path


# =========================================================
# 四、命令行参数
# =========================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="统一版决策边界构造脚本：支持不同数据集与不同 RNN 层"
    )

    # 数据集与模型
    parser.add_argument("--dataset", type=str, default="mnist",
                        help="数据集：mnist, fashion_mnist, ecg5000, custom_npz")
    parser.add_argument("--rnn_type", type=str, default="lstm",
                        choices=["lstm", "gru", "simple_rnn", "bilstm", "cnn_lstm"],
                        help="RNN 类型")
    parser.add_argument("--model_dir", type=str, default="generated_boundaries",
                        help="模型目录")
    parser.add_argument("--model_path", type=str, default=None,
                        help="指定模型文件；不指定则自动查找最新模型")
    parser.add_argument("--rnn_layer_name", type=str, default=None,
                        help="显式指定 RNN 隐藏状态层名；默认根据 rnn_type 自动定位")

    # 数据路径
    parser.add_argument("--prepared_data_dir", type=str, default="prepared_data",
                        help="train_model_configurable.py 导出的预处理数据目录")
    parser.add_argument("--train_data_path", type=str, default=None,
                        help="可选：直接指定训练数据 .npy")
    parser.add_argument("--train_labels_path", type=str, default=None,
                        help="可选：直接指定训练标签 .npy")

    # 边界构造参数
    parser.add_argument("--num_classes", type=int, default=None,
                        help="类别数；默认从模型输出或标签推断")
    parser.add_argument("--num_seeds", type=int, default=200,
                        help="用于构造边界的基准样本数量")
    parser.add_argument("--max_targets_per_seed", type=int, default=None,
                        help="每个种子最多尝试多少个目标类别；默认遍历全部其他类别")
    parser.add_argument("--max_boundaries", type=int, default=None,
                        help="最多保存多少个边界实例；默认不限制")
    parser.add_argument("--fgsm_eps", type=float, default=0.15,
                        help="定向 FGSM 最大扰动半径")
    parser.add_argument("--fgsm_steps", type=int, default=1,
                        help="定向 FGSM 迭代步数，1 表示普通 FGSM")
    parser.add_argument("--beta", type=float, default=0.01,
                        help="边界容差阈值 beta，即 |p_i - p_j| < beta")
    parser.add_argument("--binary_steps", type=int, default=20,
                        help="二分搜索迭代次数")
    parser.add_argument("--strict_beta", type=str2bool, default=True,
                        help="True: 只有满足 beta 才保存；False: 保存最接近 p_i=p_j 的点")
    parser.add_argument("--only_correct", type=str2bool, default=True,
                        help="是否只使用模型正确分类的训练样本作为基准样本")
    parser.add_argument("--require_target_success", type=str2bool, default=True,
                        help="True: 对抗样本必须被预测为目标类 j；False: 只需不同于原类 i")

    # 裁剪设置
    parser.add_argument("--clip_min", type=float, default=None,
                        help="输入最小裁剪值；MNIST/Fashion 默认 0，ECG 默认不裁剪")
    parser.add_argument("--clip_max", type=float, default=None,
                        help="输入最大裁剪值；MNIST/Fashion 默认 1，ECG 默认不裁剪")

    # 保存与复现
    parser.add_argument("--out_dir", type=str, default="generated_boundaries",
                        help="边界文件输出目录")
    parser.add_argument("--output_name", type=str, default=None,
                        help="指定输出文件名")
    parser.add_argument("--random_seed", type=int, default=42,
                        help="随机种子")
    parser.add_argument("--batch_size", type=int, default=256,
                        help="预测/隐藏状态提取批大小")
    parser.add_argument("--print_every", type=int, default=10,
                        help="每多少个基准样本打印一次进度")
    parser.add_argument("--stop_after_first_boundary_per_seed", type=str2bool, default=False,
                        help="保留接口：当前默认不启用提前跳过目标类别")

    return parser.parse_args()


def main():
    args = parse_args()

    print("🚀 统一版决策边界构造开始")
    print(f"📌 dataset={args.dataset}, rnn_type={args.rnn_type}")

    result = construct_boundaries(args)
    out_path = save_boundaries(result, args)

    meta = json.loads(str(result["meta_json"]))
    stats = meta["stats"]

    print("\n✅ 决策边界构造完成")
    print(f"💾 边界文件: {out_path}")
    print(f"📦 boundary shape: {result['boundary'].shape}")
    print(f"📦 boundary_hiddens shape: {result['boundary_hiddens'].shape}")
    print("📊 统计信息:")
    for k, v in stats.items():
        print(f"   {k}: {v}")


if __name__ == "__main__":
    main()
