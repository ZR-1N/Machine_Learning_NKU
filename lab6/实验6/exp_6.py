"""机器学习实验六：自实现 ID3、C4.5 风格增益率树和分类 CART。

训练、阈值枚举、类别子集二分、预测与树深预剪枝均在本文件实现。
scikit-learn 仅用于生成留一交叉验证索引与计算评价指标。
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, field
from itertools import combinations
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs" / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import LeaveOneOut

ALGORITHMS = ("ID3", "C4.5", "CART")
LABELS = ("否", "是")
EPS = 1e-12


def entropy(y):
    """类别熵；空集合熵记为零。"""
    counts = np.array(list(Counter(y).values()), dtype=float)
    if not counts.size:
        return 0.0
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)))


def gini(y):
    counts = np.array(list(Counter(y).values()), dtype=float)
    if not counts.size:
        return 0.0
    p = counts / counts.sum()
    return float(1.0 - np.sum(p * p))


def majority(y):
    """多数类；票数相同按固定类别顺序选择“否”。"""
    counts = Counter(y)
    return max(LABELS, key=lambda label: counts[label])


@dataclass
class Split:
    feature: str
    kind: str
    groups: list
    keys: list
    gain: float
    split_info: float
    ratio: float
    weighted_gini: float
    threshold: float | None = None
    left_values: tuple = ()


@dataclass
class Node:
    prediction: str
    counts: dict
    n_samples: int
    depth: int
    feature: str | None = None
    kind: str | None = None
    threshold: float | None = None
    left_values: tuple = ()
    known_values: tuple = ()
    children: dict = field(default_factory=dict)
    gain: float = 0.0
    gain_ratio: float = 0.0
    weighted_gini: float = 0.0
    stop_reason: str = ""


class DecisionTree:
    """适用于本实验完整离散/连续数据的决策树分类器。

    ID3: 离散属性多叉分裂，以信息增益选择属性。
    C4.5: 离散多叉/连续二叉；先筛除低于平均信息增益的属性，再比增益率。
    CART: 基尼指数；离散属性枚举非重复取值子集二分，连续属性阈值二分。
    """
    def __init__(self, algorithm="ID3", continuous=(), max_depth=None):
        if algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm 必须为 {ALGORITHMS}")
        if max_depth is not None and (not isinstance(max_depth, int) or max_depth < 0):
            raise ValueError("max_depth 必须为非负整数或 None")
        self.algorithm = algorithm
        self.continuous = tuple(continuous)
        self.max_depth = max_depth
        self.root = None
        self.features = []
        self.split_log = []

    def _make_split(self, y, feature, kind, groups, keys, threshold=None, left_values=()):
        weights = np.array([len(g) / len(y) for g in groups])
        gain = entropy(y) - sum(w * entropy(y[g]) for w, g in zip(weights, groups))
        split_info = float(-np.sum(weights * np.log2(weights)))
        weighted_gini = sum(w * gini(y[g]) for w, g in zip(weights, groups))
        return Split(feature, kind, groups, keys, float(gain), split_info,
                     float(gain / split_info) if split_info > EPS else 0.0,
                     float(weighted_gini), threshold, tuple(left_values))

    def _candidates(self, X, y, features):
        """为当前节点枚举所有合法分裂；连续值只用当前训练节点样本。"""
        candidates = []
        for feature in features:
            values = X[feature].to_numpy()
            unique = sorted(pd.unique(values).tolist())
            if len(unique) < 2:
                continue
            if feature in self.continuous:
                for low, high in zip(unique[:-1], unique[1:]):
                    threshold = float(low + (high - low) / 2)
                    groups = [np.flatnonzero(values <= threshold), np.flatnonzero(values > threshold)]
                    candidates.append(self._make_split(y, feature, "continuous", groups,
                                                       ["le", "gt"], threshold))
            elif self.algorithm == "CART":
                # 每种无序二分只枚举一次：固定第一个取值在左侧。
                anchor, remaining = unique[0], unique[1:]
                for size in range(len(remaining) + 1):
                    for subset in combinations(remaining, size):
                        left_values = (anchor,) + subset
                        if len(left_values) == len(unique):
                            continue
                        left = np.isin(values, left_values)
                        groups = [np.flatnonzero(left), np.flatnonzero(~left)]
                        candidates.append(self._make_split(y, feature, "subset", groups,
                                                           ["in", "out"], left_values=left_values))
            else:
                groups = [np.flatnonzero(values == value) for value in unique]
                candidates.append(self._make_split(y, feature, "categorical", groups, unique))
        return candidates

    def _select_split(self, X, y, features):
        candidates = self._candidates(X, y, features)
        if not candidates:
            return None
        if self.algorithm == "ID3":
            return max(candidates, key=lambda s: s.gain)
        if self.algorithm == "CART":
            return min(candidates, key=lambda s: s.weighted_gini)
        # 连续属性先选信息增益最大的阈值，每个属性保留一个候选。
        by_feature = []
        for feature in features:
            items = [s for s in candidates if s.feature == feature]
            if items:
                by_feature.append(max(items, key=lambda s: s.gain))
        average_gain = float(np.mean([s.gain for s in by_feature]))
        eligible = [s for s in by_feature if s.gain + EPS >= average_gain and s.gain > EPS]
        return max(eligible, key=lambda s: s.ratio) if eligible else None

    def _build(self, X, y, features, depth):
        node = Node(majority(y), dict(Counter(y)), len(y), depth)
        if len(node.counts) == 1:
            node.stop_reason = "pure"
            return node
        if self.max_depth is not None and depth >= self.max_depth:
            node.stop_reason = "max_depth"
            return node
        if not features:
            node.stop_reason = "no_features"
            return node
        split = self._select_split(X, y, features)
        improvement = (gini(y) - split.weighted_gini if self.algorithm == "CART" else split.gain) if split else 0
        if split is None or improvement <= EPS:
            node.stop_reason = "no_positive_improvement"
            return node
        node.feature, node.kind = split.feature, split.kind
        node.threshold, node.left_values = split.threshold, split.left_values
        node.known_values = tuple(sorted(X[split.feature].unique())) if split.kind != "continuous" else ()
        node.gain, node.gain_ratio = split.gain, split.ratio
        node.weighted_gini = split.weighted_gini
        self.split_log.append({"depth": depth, "n_samples": len(y), "feature": split.feature,
                               "kind": split.kind, "threshold": split.threshold,
                               "gain": split.gain, "gain_ratio": split.ratio,
                               "weighted_gini": split.weighted_gini})
        remaining = [f for f in features if f != split.feature] if split.kind == "categorical" else features
        for key, group in zip(split.keys, split.groups):
            node.children[key] = self._build(X.iloc[group].reset_index(drop=True), y[group], remaining, depth + 1)
        return node

    def fit(self, X, y):
        if not isinstance(X, pd.DataFrame) or not len(X):
            raise ValueError("X 必须是非空 DataFrame")
        if X.isna().any().any() or pd.isna(y).any():
            raise ValueError("本实验实现不接受缺失值")
        self.features = list(X.columns)
        if "编号" in self.features or "好瓜" in self.features:
            raise ValueError("编号与标签不能作为训练特征")
        if self.algorithm == "ID3" and self.continuous:
            raise ValueError("原始 ID3 仅处理离散属性")
        if not set(self.continuous).issubset(self.features):
            raise ValueError("连续属性不在特征中")
        y = np.asarray(y, dtype=str)
        if len(y) != len(X) or not set(y).issubset(LABELS):
            raise ValueError("标签长度不一致或存在未知类别")
        self.split_log = []
        self.root = self._build(X.reset_index(drop=True), y, self.features, 0)
        return self

    def predict_one(self, row, return_path=False):
        if self.root is None:
            raise RuntimeError("模型尚未拟合")
        node, path, fallback = self.root, [], False
        while node.children:
            value = row[node.feature]
            if pd.isna(value):
                raise ValueError("预测样本含缺失值")
            if node.kind == "continuous":
                key = "le" if float(value) <= node.threshold else "gt"
                condition = f"{node.feature}{'≤' if key == 'le' else '>'}{node.threshold:.4f}"
            elif value not in node.known_values:
                path.append(f"{node.feature}={value}（未见取值，回退节点多数类）")
                fallback = True
                break
            elif node.kind == "subset":
                key = "in" if value in node.left_values else "out"
                condition = f"{node.feature}{'∈' if key == 'in' else '∉'}{list(node.left_values)}"
            else:
                key, condition = value, f"{node.feature}={value}"
            path.append(condition)
            node = node.children[key]
        path.append(f"预测={node.prediction}")
        return (node.prediction, " → ".join(path), fallback) if return_path else node.prediction

    def predict(self, X):
        return np.array([self.predict_one(row) for _, row in X.iterrows()])

    def complexity(self):
        def visit(node):
            values = [visit(child) for child in node.children.values()]
            return {"nodes": 1 + sum(v["nodes"] for v in values),
                    "leaves": sum(v["leaves"] for v in values) if values else 1,
                    "depth": max([v["depth"] for v in values], default=node.depth)}
        return visit(self.root)

    def export(self):
        return asdict(self.root)


def load_data(directory):
    data = {}
    for number in (1, 2):
        train = pd.read_csv(directory / f"Watermelon-train{number}.csv", encoding="gbk")
        test = pd.read_csv(directory / f"Watermelon-test{number}.csv", encoding="gbk")
        if train.columns.tolist() != test.columns.tolist():
            raise ValueError("训练与测试列不一致")
        if train.isna().any().any() or test.isna().any().any():
            raise ValueError("原始数据含缺失值")
        features = [c for c in train if c not in ("编号", "好瓜")]
        data[number] = (train, test, features)
    return data


def audit_data(train, test, features):
    """相同特征按原始 CSV 精确比较；密度不同的样本不算重复。"""
    intra, overlap = [], []
    for i, row in train.iterrows():
        for j in range(i):
            other = train.iloc[j]
            if all(row[f] == other[f] for f in features):
                intra.append({"train_id_1": int(other["编号"]), "train_id_2": int(row["编号"]),
                              "label_conflict": bool(other["好瓜"] != row["好瓜"])})
    for _, row in test.iterrows():
        for _, other in train.iterrows():
            if all(row[f] == other[f] for f in features):
                overlap.append({"test_id": int(row["编号"]), "train_id": int(other["编号"]),
                                "test_label": row["好瓜"], "train_label": other["好瓜"],
                                "label_conflict": bool(row["好瓜"] != other["好瓜"])})
    return {"train_shape": list(train.shape), "test_shape": list(test.shape), "features": features,
            "train_counts": train["好瓜"].value_counts().to_dict(),
            "test_counts": test["好瓜"].value_counts().to_dict(),
            "train_duplicate_pairs": intra, "overlap_pairs": overlap,
            "n_overlap_test": len({r["test_id"] for r in overlap}),
            "n_conflicting_overlap_test": len({r["test_id"] for r in overlap if r["label_conflict"]})}


def select_depth(X, y, algorithm, continuous, depths=(0, 1, 2, 3, 4, 5, None)):
    """仅用训练集留一验证选树深；准确数相同优先平均叶子少、树深小。"""
    records = []
    for depth in depths:
        correct, leaves, used_depths, validation_predictions = 0, [], [], []
        for train_idx, valid_idx in LeaveOneOut().split(X):
            model = DecisionTree(algorithm, continuous, depth).fit(X.iloc[train_idx], y[train_idx])
            prediction = model.predict(X.iloc[valid_idx])[0]
            validation_predictions.append(str(prediction))
            correct += int(prediction == y[valid_idx][0])
            info = model.complexity()
            leaves.append(info["leaves"])
            used_depths.append(info["depth"])
        records.append({"algorithm": algorithm, "max_depth": "unlimited" if depth is None else depth,
                        "correct": correct, "total": len(X), "cv_accuracy": correct / len(X),
                        "mean_leaves": float(np.mean(leaves)), "mean_depth": float(np.mean(used_depths)),
                        "validation_predictions": json.dumps(validation_predictions, ensure_ascii=False)})
    best = min(records, key=lambda r: (-r["correct"], r["mean_leaves"], r["mean_depth"],
                                      math.inf if r["max_depth"] == "unlimited" else r["max_depth"]))
    chosen = None if best["max_depth"] == "unlimited" else int(best["max_depth"])
    for r in records:
        r["selected"] = r is best
    return chosen, records


def metrics(y, pred):
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, labels=LABELS,
                                                             average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)), "correct": int(np.sum(np.asarray(y) == pred)),
            "total": len(y), "macro_precision": float(precision), "macro_recall": float(recall),
            "macro_f1": float(f1), "confusion_matrix": confusion_matrix(y, pred, labels=LABELS).tolist()}


def export_diagnostics(summary, prediction_rows, output):
    """已固定模型的事后诊断，不将分组成绩用于选择树深或规则。"""
    predictions = pd.DataFrame(prediction_rows)
    class_rows, overlap_rows, transition_rows = [], [], []
    for (number, algorithm), group in predictions.groupby(["dataset", "algorithm"], sort=False):
        before = group[group.stage == "unpruned"].set_index("test_id")
        after = group[group.stage == "pruned"].set_index("test_id")
        transition_rows.append({"dataset": number, "algorithm": algorithm,
            "both_correct": int((before.correct & after.correct).sum()),
            "corrected": int((~before.correct & after.correct).sum()),
            "introduced_errors": int((before.correct & ~after.correct).sum()),
            "both_wrong": int((~before.correct & ~after.correct).sum())})
        audit = summary["audit"][str(number)]
        conflicting = {r["test_id"] for r in audit["overlap_pairs"] if r["label_conflict"]}
        matched = {r["test_id"] for r in audit["overlap_pairs"]}
        groups = {"consistent_overlap": matched - conflicting, "conflicting_overlap": conflicting,
                  "nonoverlap": set(before.index) - matched}
        for stage in ("unpruned", "pruned"):
            selected = group[group.stage == stage]
            precision, recall, f1, support = precision_recall_fscore_support(
                selected.true_label, selected.prediction, labels=LABELS, zero_division=0)
            for i, label in enumerate(LABELS):
                class_rows.append({"dataset": number, "algorithm": algorithm, "stage": stage,
                    "label": label, "support": int(support[i]), "precision": float(precision[i]),
                    "recall": float(recall[i]), "f1": float(f1[i])})
            for name, ids in groups.items():
                subset = selected[selected.test_id.isin(ids)]
                overlap_rows.append({"dataset": number, "algorithm": algorithm, "stage": stage,
                    "group": name, "correct": int(subset.correct.sum()), "total": len(subset),
                    "accuracy": float(subset.correct.mean()) if len(subset) else None})
    save_csv(output / "class_metrics.csv", class_rows)
    save_csv(output / "overlap_group_metrics.csv", overlap_rows)
    save_csv(output / "pruning_transitions.csv", transition_rows)


def export_leaf_rules(model, number, algorithm, stage):
    rows = []
    def visit(node, conditions):
        if not node.children:
            rows.append({"dataset": number, "algorithm": algorithm, "stage": stage,
                         "rule": " 且 ".join(conditions) if conditions else "所有样本",
                         "prediction": node.prediction, "n_samples": node.n_samples,
                         "negative": node.counts.get("否", 0), "positive": node.counts.get("是", 0)})
            return
        for key, child in node.children.items():
            if node.kind == "continuous":
                condition = f"{node.feature}{'≤' if key == 'le' else '>'}{node.threshold:.4f}"
            elif node.kind == "subset":
                condition = f"{node.feature}{'∈' if key == 'in' else '∉'}{{{','.join(node.left_values)}}}"
            else:
                condition = f"{node.feature}={key}"
            visit(child, conditions + [condition])
    visit(model.root, [])
    return rows


def save_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def configure_plots():
    available = {font.name for font in font_manager.fontManager.ttflist}
    plt.rcParams["font.sans-serif"] = [f for f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans") if f in available]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 10


def node_text(node):
    counts = "/".join(f"{label}:{node.counts.get(label, 0)}" for label in LABELS)
    if not node.children:
        return f"预测：{node.prediction}\nn={node.n_samples}  {counts}"
    rule = (f"{node.feature} ≤ {node.threshold:.4f}" if node.kind == "continuous" else
            f"{node.feature} ∈ {{{','.join(node.left_values)}}}" if node.kind == "subset" else node.feature)
    return f"{rule}\nn={node.n_samples}  {counts}"


def plot_tree(model, title, path):
    positions, edges, nodes = {}, [], []
    leaf_cursor = [0]
    def layout(node):
        nodes.append(node)
        children = []
        for key, child in node.children.items():
            children.append(layout(child))
            text = {"le": "是（≤）", "gt": "否（>）", "in": "属于", "out": "不属于"}.get(key, str(key)) if node.kind != "categorical" else str(key)
            edges.append((node, child, text))
        x = float(np.mean(children)) if children else leaf_cursor[0]
        if not children:
            leaf_cursor[0] += 1
        positions[id(node)] = (x, -node.depth)
        return x
    layout(model.root)
    info = model.complexity()
    fig, ax = plt.subplots(figsize=(max(8.5, leaf_cursor[0] * 1.6), max(3.7, (info["depth"] + 1) * 1.5)))
    for parent, child, label in edges:
        x1, y1 = positions[id(parent)]
        x2, y2 = positions[id(child)]
        ax.plot([x1, x2], [y1, y2], color="#8b96a3", linewidth=1.4, zorder=1)
        ax.text(x1 * .4 + x2 * .6, y1 * .4 + y2 * .6 + .03, label, ha="center", fontsize=10,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1}, zorder=3)
    for node in nodes:
        x, y = positions[id(node)]
        color = "#e1f1e9" if not node.children and node.prediction == "是" else "#fae6df" if not node.children else "#e5edf7"
        ax.text(x, y, node_text(node), ha="center", va="center", fontsize=12,
                bbox={"boxstyle": "round,pad=.5", "facecolor": color, "edgecolor": "#788da3"}, zorder=4)
    ax.set_xlim(-.8, max(.8, leaf_cursor[0] - .2))
    ax.set_ylim(-info["depth"] - .6, .6)
    ax.axis("off")
    ax.set_title(title + f"\n深度={info['depth']}，叶子数={info['leaves']}，节点数={info['nodes']}", pad=20)
    fig.tight_layout()
    fig.savefig(path, dpi=230, bbox_inches="tight")
    plt.close(fig)


def plot_cv(rows, path):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
    for number, ax in enumerate(axes, 1):
        for algorithm in ("ID3", "C4.5", "CART"):
            records = [r for r in rows if r["dataset"] == number and r["algorithm"] == algorithm]
            if records:
                ax.plot(range(len(records)), [r["cv_accuracy"] * 100 for r in records], "o-", label=algorithm)
        ax.set_title(f"数据集{number}：训练集留一验证")
        ax.set_xlabel("候选最大树深（∞表示不限制）")
        ax.set_xticks(range(7), ["0", "1", "2", "3", "4", "5", "∞"])
        ax.set_ylabel("留一验证准确率（%）")
        ax.set_ylim(0, 105)
        ax.grid(alpha=.22)
        ax.legend()
    fig.savefig(path, dpi=230, bbox_inches="tight")
    plt.close(fig)


def plot_results(rows, path):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), constrained_layout=True)
    for number, ax in enumerate(axes, 1):
        algorithms = [a for a in ALGORITHMS if any(r["dataset"] == number and r["algorithm"] == a for r in rows)]
        for offset, stage, color in ((-.18, "unpruned", "#527ead"), (.18, "pruned", "#df984f")):
            selected = [next(r for r in rows if r["dataset"] == number and r["algorithm"] == a and r["stage"] == stage) for a in algorithms]
            bars = ax.bar(np.arange(len(algorithms)) + offset, [r["test_accuracy"] * 100 for r in selected], .34,
                          color=color, label="剪枝前" if stage == "unpruned" else "剪枝后")
            ax.bar_label(bars, labels=[f"{r['test_correct']}/{r['test_total']}" for r in selected], padding=3)
        ax.set_xticks(range(len(algorithms)), algorithms)
        ax.set_title(f"数据集{number}：固定测试集准确率")
        ax.set_ylim(0, 115)
        ax.set_ylabel("准确率（%）")
        ax.legend()
        ax.grid(axis="y", alpha=.22)
    fig.savefig(path, dpi=230, bbox_inches="tight")
    plt.close(fig)


def plot_confusions(models, data, path):
    selected = [(1, "ID3", "unpruned"), (1, "ID3", "pruned"),
                (2, "C4.5", "unpruned"), (2, "C4.5", "pruned")]
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 7), constrained_layout=True)
    for ax, key in zip(axes.flat, selected):
        number, algorithm, stage = key
        _, test, features = data[number]
        pred = models[key].predict(test[features])
        matrix = confusion_matrix(test["好瓜"], pred, labels=LABELS)
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, len(test) // 2))
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=17,
                        color="white" if matrix[i, j] > len(test) / 4 else "#1d3557")
        ax.set_xticks([0, 1], ["否", "是"])
        ax.set_yticks([0, 1], ["否", "是"])
        ax.set_xlabel("预测类别")
        ax.set_ylabel("真实类别")
        ax.set_title(f"数据集{number} {algorithm} {'剪枝前' if stage == 'unpruned' else '剪枝后'}")
    fig.savefig(path, dpi=230, bbox_inches="tight")
    plt.close(fig)


def screenshot_table(title, frame, path, widths=None):
    """将实际结果表渲染为图片，便于报告直接展示运行结果。"""
    fig, ax = plt.subplots(figsize=(11.6, max(2.4, .38 * (len(frame) + 2))))
    ax.axis("off")
    ax.set_title(title, pad=18, fontsize=13)
    table = ax.table(cellText=frame.astype(str).values, colLabels=frame.columns,
                     loc="center", cellLoc="center", colWidths=widths)
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.7)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#d3dce6")
        if r == 0:
            cell.set_facecolor("#dfe9f4")
            cell.set_text_props(weight="bold")
        else:
            cell.set_facecolor("#f6f8fb" if r % 2 else "white")
    fig.tight_layout()
    fig.savefig(path, dpi=230, bbox_inches="tight")
    plt.close(fig)


def plot_density_candidates(rows, train, chosen_threshold, path):
    candidates = pd.DataFrame([r for r in rows if r["dataset"] == 2 and r["algorithm"] == "C4.5" and r["feature"] == "密度"])
    fig, axes = plt.subplots(2, 1, figsize=(10.4, 6.6), constrained_layout=True,
                              gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(candidates.threshold, candidates.gain, "o-", label="信息增益")
    axes[0].plot(candidates.threshold, candidates.gain_ratio, "s-", label="增益率")
    axes[0].axvline(chosen_threshold, color="#b84938", linestyle="--", label=f"选定阈值 {chosen_threshold:.4f}")
    axes[0].set_ylabel("划分准则数值")
    axes[0].set_title("C4.5 根节点：仅用 train2 生成的16个密度候选阈值")
    axes[0].legend(ncol=3, fontsize=9)
    axes[0].grid(alpha=.2)
    for index, label in enumerate(LABELS):
        values = train.loc[train["好瓜"] == label, "密度"].to_numpy()
        axes[1].scatter(values, np.full(len(values), index), s=50, label=label)
    axes[1].axvline(chosen_threshold, color="#b84938", linestyle="--")
    axes[1].set_yticks([0, 1], LABELS)
    axes[1].set_ylim(-.5, 1.5)
    axes[1].set_xlabel("密度")
    axes[1].set_ylabel("训练标签")
    axes[1].grid(alpha=.2)
    fig.savefig(path, dpi=230, bbox_inches="tight")
    plt.close(fig)


def run_experiment(data_dir, output):
    output.mkdir(parents=True, exist_ok=True)
    (output / "trees").mkdir(exist_ok=True)
    configure_plots()
    data = load_data(data_dir)
    summary = {"configuration": {"labels": LABELS, "depth_definition": "root depth = 0",
                                  "pruning": "training-only leave-one-out depth selection",
                                  "tie_break": "否 before 是; original feature order; ascending thresholds"},
               "audit": {}, "models": [], "selected_depths": {}}
    cv_rows, result_rows, prediction_rows, models, candidates_rows = [], [], [], {}, []
    rule_rows = []
    for number, (train, test, features) in data.items():
        X, y = train[features], train["好瓜"].to_numpy()
        continuous = ("密度",) if "密度" in features else ()
        summary["audit"][str(number)] = audit_data(train, test, features)
        algorithms = ALGORITHMS if number == 1 else ("C4.5", "CART")
        for algorithm in algorithms:
            chosen, cv = select_depth(X, y, algorithm, continuous)
            cv_rows.extend({"dataset": number, **r} for r in cv)
            summary["selected_depths"][f"dataset{number}_{algorithm}"] = chosen
            for stage, depth in (("unpruned", None), ("pruned", chosen)):
                model = DecisionTree(algorithm, continuous, depth).fit(X, y)
                models[(number, algorithm, stage)] = model
                rule_rows.extend(export_leaf_rules(model, number, algorithm, stage))
                train_metrics = metrics(y, model.predict(X))
                test_pred = model.predict(test[features])
                test_metrics = metrics(test["好瓜"].to_numpy(), test_pred)
                key = f"dataset{number}_{algorithm.replace('.', '')}_{stage}"
                row = {"dataset": number, "algorithm": algorithm, "stage": stage,
                       "max_depth": "unlimited" if depth is None else depth,
                       "train_accuracy": train_metrics["accuracy"],
                       "test_accuracy": test_metrics["accuracy"], "test_correct": test_metrics["correct"],
                       "test_total": len(test), "macro_f1": test_metrics["macro_f1"],
                       **model.complexity()}
                result_rows.append(row)
                summary["models"].append({**row, "train_metrics": train_metrics, "test_metrics": test_metrics,
                                           "root_feature": model.root.feature, "root_threshold": model.root.threshold})
                (output / "trees" / f"{key}.json").write_text(json.dumps(model.export(), ensure_ascii=False, indent=2), encoding="utf-8")
                plot_tree(model, f"数据集{number} {algorithm} {'剪枝前' if stage == 'unpruned' else '剪枝后'}", output / "trees" / f"{key}.png")
                for idx, sample in test.iterrows():
                    predicted, path, fallback = model.predict_one(sample, return_path=True)
                    prediction_rows.append({"dataset": number, "algorithm": algorithm, "stage": stage,
                                            "test_id": int(sample["编号"]), "true_label": sample["好瓜"],
                                            "prediction": predicted, "correct": predicted == sample["好瓜"],
                                            "fallback": fallback, "path": path})
                if stage == "unpruned":
                    for split in model._candidates(X, y, features):
                        candidates_rows.append({"dataset": number, "algorithm": algorithm,
                                                "feature": split.feature, "kind": split.kind,
                                                "threshold": split.threshold,
                                                "left_values": "/".join(split.left_values),
                                                "gain": split.gain, "split_info": split.split_info,
                                                "gain_ratio": split.ratio, "weighted_gini": split.weighted_gini})
        preview = test.head(3).copy()
        screenshot_table(f"Watermelon-test{number}.csv 前3行；形状={test.shape}", preview,
                         output / f"data{number}_preview.png")
    save_csv(output / "metrics.csv", result_rows)
    save_csv(output / "depth_cross_validation.csv", cv_rows)
    save_csv(output / "test_predictions.csv", prediction_rows)
    save_csv(output / "root_split_candidates.csv", candidates_rows)
    save_csv(output / "leaf_rules.csv", rule_rows)
    export_diagnostics(summary, prediction_rows, output)
    plot_density_candidates(candidates_rows, data[2][0], models[(2, "C4.5", "unpruned")].root.threshold,
                             output / "density_threshold_candidates.png")
    overlap_rows = [{"dataset": number, **row} for number, audit in summary["audit"].items() for row in audit["overlap_pairs"]]
    save_csv(output / "train_test_overlap.csv", overlap_rows)
    plot_cv(cv_rows, output / "depth_cross_validation.png")
    plot_results(result_rows, output / "accuracy_comparison.png")
    plot_confusions(models, data, output / "primary_confusion_matrices.png")
    view = pd.DataFrame([{"数据集": r["dataset"], "算法": r["algorithm"], "阶段": "剪枝前" if r["stage"] == "unpruned" else "剪枝后",
                          "训练准确率": f"{r['train_accuracy']:.2%}", "测试准确率": f"{r['test_accuracy']:.2%}",
                          "树深": r["depth"], "叶子数": r["leaves"]} for r in result_rows])
    screenshot_table("实验六：实际运行结果", view, output / "results_table.png")
    (output / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["机器学习实验六：决策树分类器", "树深以根节点为0计算；剪枝方案仅用训练集留一验证选择。"]
    lines.extend(f"数据集{r['dataset']} {r['algorithm']:4s} {r['stage']:8s} | "
                 f"测试准确率={r['test_accuracy']:.2%} ({r['test_correct']}/{r['test_total']}) | "
                 f"深度={r['depth']} 叶子={r['leaves']}" for r in result_rows)
    (output / "console_results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(11, 5.0))
    ax.axis("off")
    ax.text(.02, .96, "\n".join(lines), transform=ax.transAxes, va="top",
            fontsize=13.2, linespacing=1.65, color="#26374c")
    fig.tight_layout()
    fig.savefig(output / "console_results.png", dpi=230, bbox_inches="tight")
    plt.close(fig)
    print("\n".join(lines))
    return summary


def main():
    parser = argparse.ArgumentParser(description="运行自实现决策树实验")
    parser.add_argument("--data", type=Path, default=ROOT / "实验数据")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    run_experiment(args.data, args.output)


if __name__ == "__main__":
    main()
