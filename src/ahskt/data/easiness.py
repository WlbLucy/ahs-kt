"""题目/知识点难度平滑字段（easiness / confidence）的补齐与一致性校验。

背景
----
``difficulty_mode = "smoothed_target_calibration"`` 依赖 ``question_easiness`` /
``concept_easiness`` / ``question_confidence`` / ``concept_confidence`` 四个字段。
这些字段由数据构建脚本（如 ``src/ahskt/data/assist2009.py``）写入 npz；但不同数据集
的构建脚本版本不同，会出现两种情况：

1. 字段缺失（例如 assist2012）——``SequenceBundle.__post_init__`` 会补零，
   模型不会报错，难度分支会退化成常数，静默失效；
2. 字段存在但退化（alpha=0 时 ``confidence`` 恒为 1）——可靠性加权失去意义。

本模块提供两件事：

* ``compute_easiness_tables``：只用 **训练集** 统计量估计每个题目/知识点的
  平滑正确率与置信度（Beta 先验，先验均值取训练集全局正确率）；
* ``ensure_easiness_fields``：在加载数据后按需补齐，并把「配置里的全局难度」
  与「数据实际全局难度」作对比，不一致时给出警告。

设计原则：验证集/测试集一律沿用训练集的统计量，避免信息泄漏；补齐只在内存中进行，
不修改原始 npz（需要入库请用 ``scripts/patch_easiness_npz.py``）。
"""

from __future__ import annotations

import sys

import numpy as np

FLOAT_FIELDS = ("question_easiness", "concept_easiness", "question_confidence", "concept_confidence")


def _masked_counts_sums(ids, responses, mask, num_ids):
    """按 id 统计有效交互的计数与正确次数。"""
    ids = np.asarray(ids).ravel()
    responses = np.asarray(responses, dtype=np.float64).ravel()
    valid = np.asarray(mask).ravel() > 0
    if ids.size and ids.max(initial=0) >= num_ids:
        raise ValueError(
            f"id 超出范围: 最大 id={int(ids.max())}, num_ids={num_ids}，请检查配置里的数量设置"
        )
    counts = np.bincount(ids[valid], minlength=num_ids).astype(np.float64)
    sums = np.bincount(ids[valid], weights=responses[valid], minlength=num_ids).astype(np.float64)
    return counts, sums


def compute_easiness_tables(train_bundle, num_questions=None, num_concepts=None,
                            question_alpha=5.0, concept_alpha=5.0):
    """返回 (question_table, concept_table, meta)，表中每项为 (easiness, confidence)。"""
    q_ids = np.asarray(train_bundle.question_ids)
    c_ids = np.asarray(train_bundle.concept_ids)
    # 部分数据集（如合成 demo）用 1-based id，表大小要取「配置值」与「实际最大 id+1」的较大者
    n_q = int(max(num_questions or 0, int(q_ids.max(initial=0)) + 1))
    n_c = int(max(num_concepts or 0, int(c_ids.max(initial=0)) + 1))

    mask = np.asarray(train_bundle.mask)
    responses = np.asarray(train_bundle.responses)
    valid = mask > 0
    global_mean = float(responses[valid].mean()) if valid.any() else 0.5
    global_mean = float(np.clip(global_mean, 1e-6, 1 - 1e-6))

    def build(ids, alpha, num_ids):
        counts, sums = _masked_counts_sums(ids, responses, mask, num_ids)
        easiness = (sums + alpha * global_mean) / (counts + alpha)
        confidence = counts / (counts + alpha) if alpha > 0 else np.ones_like(counts)
        return easiness.astype(np.float32), confidence.astype(np.float32), counts

    q_ease, q_conf, q_counts = build(q_ids, float(question_alpha), n_q)
    c_ease, c_conf, c_counts = build(c_ids, float(concept_alpha), n_c)

    meta = {
        "global_easiness": global_mean,
        "question_alpha": float(question_alpha),
        "concept_alpha": float(concept_alpha),
        "num_questions": n_q,
        "num_concepts": n_c,
        "seen_questions": int((q_counts > 0).sum()),
        "seen_concepts": int((c_counts > 0).sum()),
    }
    return (q_ease, q_conf), (c_ease, c_conf), meta


def _gather(table, ids, mask):
    values = np.take(table, np.clip(np.asarray(ids), 0, table.size - 1)).astype(np.float32)
    return values * (np.asarray(mask) > 0).astype(np.float32)


def _is_degenerate(bundle, field_name, mask):
    """判断字段是否「等于没给」：全零、或有效位置上方差为零。"""
    value = getattr(bundle, field_name, None)
    if value is None:
        return True, "字段缺失"
    value = np.asarray(value, dtype=np.float64)
    valid = np.asarray(mask) > 0
    if not valid.any():
        return True, "无有效交互"
    selected = value[valid]
    if float(np.abs(selected).max()) == 0.0:
        return True, "有效位置全为 0（未写入）"
    if float(selected.std()) < 1e-8:
        return True, f"有效位置为常数 {float(selected.mean()):.4f}（无区分度）"
    return False, ""


def fill_bundle_easiness(bundle, question_table, concept_table):
    """把统计表按交互映射回序列形状，返回新字段字典。"""
    mask = np.asarray(bundle.mask)
    q_ease, q_conf = question_table
    c_ease, c_conf = concept_table
    return {
        "question_easiness": _gather(q_ease, bundle.question_ids, mask),
        "concept_easiness": _gather(c_ease, bundle.concept_ids, mask),
        "question_confidence": _gather(q_conf, bundle.question_ids, mask),
        "concept_confidence": _gather(c_conf, bundle.concept_ids, mask),
    }


def ensure_easiness_fields(train_bundle, valid_bundle, test_bundle, config,
                           mode=None, logger=None):
    """按需补齐三个切分的难度平滑字段，返回统计信息字典。

    mode 取值：
      * ``"auto"``（默认）：字段缺失或退化时用训练集统计量补齐，否则保持原样；
      * ``"recompute"``：忽略 npz 中的字段，一律用训练集统计量重算；
      * ``"off"``：不做任何处理（保留旧的补零行为）。
    """
    log = logger or (lambda msg: print(msg, file=sys.stderr))
    dataset_cfg = getattr(config, "dataset", None)
    mode = (mode or getattr(dataset_cfg, "easiness_mode", "auto") or "auto").lower()
    if mode == "off":
        return {"mode": "off", "filled": False}

    q_alpha = float(getattr(dataset_cfg, "question_alpha", 5.0))
    c_alpha = float(getattr(dataset_cfg, "concept_alpha", 5.0))
    tolerance = float(getattr(dataset_cfg, "easiness_tolerance", 0.03))
    model_cfg = getattr(config, "model", None)

    degenerate = {}
    if mode != "recompute":
        for field in FLOAT_FIELDS:
            bad, reason = _is_degenerate(train_bundle, field, train_bundle.mask)
            if bad:
                degenerate[field] = reason

    need_fill = mode == "recompute" or bool(degenerate)
    stats = {"mode": mode, "filled": False, "degenerate": degenerate}

    if need_fill:
        question_table, concept_table, meta = compute_easiness_tables(
            train_bundle,
            num_questions=getattr(model_cfg, "num_questions", None),
            num_concepts=getattr(model_cfg, "num_concepts", None),
            question_alpha=q_alpha,
            concept_alpha=c_alpha,
        )
        for bundle, name in ((train_bundle, "train"), (valid_bundle, "valid"), (test_bundle, "test")):
            for field, value in fill_bundle_easiness(bundle, question_table, concept_table).items():
                setattr(bundle, field, value)
        stats.update({"filled": True, "filled_splits": ["train", "valid", "test"], "meta": meta})
        if mode == "recompute":
            log("[easiness] 已用训练集统计量重算难度平滑字段（alpha_q=%.1f, alpha_c=%.1f）"
                % (q_alpha, c_alpha))
        else:
            log("[easiness] 检测到字段退化，已用训练集统计量补齐：" +
                "; ".join(f"{k}={v}" for k, v in degenerate.items()))
            log("[easiness] 训练集全局正确率=%.4f，涉及题目 %d 个、知识点 %d 个"
                % (meta["global_easiness"], meta["seen_questions"], meta["seen_concepts"]))
        # 置信度若在有效位置几乎不变，说明 alpha 相对样本量过小，可靠性加权形同虚设
        valid_mask = np.asarray(train_bundle.mask) > 0
        for level, field, key in (
            ("题目", "question_confidence", "question_alpha"),
            ("知识点", "concept_confidence", "concept_alpha"),
        ):
            values = np.asarray(getattr(train_bundle, field))[valid_mask]
            if values.size and float(values.std()) < 0.01:
                log("[easiness] 提示：%s置信度几乎饱和（均值 %.4f，标准差 %.4f），"
                    "建议在 dataset 配置里把 %s 调大（如 100）以恢复区分度。"
                    % (level, float(values.mean()), float(values.std()), key))
        stats["global_easiness"] = meta["global_easiness"]
    else:
        valid = np.asarray(train_bundle.mask) > 0
        stats["global_easiness"] = float(np.asarray(train_bundle.question_easiness)[valid].mean())

    # 与配置里的全局难度对比：偏移会让 delta 特征整体平移（模型可用偏置吸收，但应当知情）
    configured = float(getattr(model_cfg, "question_global_easiness", 0.5))
    gap = stats["global_easiness"] - configured
    stats["configured_global_easiness"] = configured
    stats["global_gap"] = gap
    if abs(gap) > tolerance:
        log(
            "[easiness] 警告：配置 question_global_easiness=%.4f，数据实际=%.4f，偏差 %.4f。"
            "delta 特征会整体平移，建议用 scripts/patch_easiness_npz.py --sync-config 校准。"
            % (configured, stats["global_easiness"], gap)
        )
    return stats
