"""机器学习实验五：手写层次聚类与链接策略比较。

层次聚类、距离更新、树切分均由本文件实现。scikit-learn 仅用于生成
make_blobs/make_moons 数据以及计算外部 ARI 和内部 silhouette 指标。
"""
from __future__ import annotations

import argparse
import csv
import heapq
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / "outputs" / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from itertools import permutations
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score, silhouette_score


LINKAGES = ("single", "complete", "average")
LINKAGE_CN = {"single": "单链接", "complete": "全链接", "average": "平均链接"}
LINKAGE_EN = {"single": "Single", "complete": "Complete", "average": "Average"}
K_VALUES = (2, 3, 5, 6)


class HierarchicalClustering:
    """基于欧氏距离和 Lance–Williams 更新的自实现凝聚层次聚类。

    使用最小堆选择当前最近的有效簇对；合并后的簇间距离按链接定义更新。
    这与每次重新枚举所有跨簇样本对的定义等价，避免对每个 k 重做整棵树。
    """

    def __init__(self, n_clusters: int = 3, linkage: str = "single"):
        if linkage not in LINKAGES:
            raise ValueError(f"linkage 必须为 {LINKAGES} 之一")
        self.n_clusters = int(n_clusters)
        self.linkage = linkage
        self.labels_: np.ndarray | None = None
        self.children_: np.ndarray | None = None
        self.distances_: np.ndarray | None = None
        self.sizes_: np.ndarray | None = None
        self.n_features_in_: int | None = None

    @staticmethod
    def _validate_pair(cluster1, cluster2, dist_matrix):
        a, b = np.asarray(cluster1, dtype=int), np.asarray(cluster2, dtype=int)
        d = np.asarray(dist_matrix, dtype=float)
        if a.size == 0 or b.size == 0:
            raise ValueError("簇不能为空")
        if d.ndim != 2 or d.shape[0] != d.shape[1]:
            raise ValueError("dist_matrix 必须为方阵")
        if np.any(a < 0) or np.any(b < 0) or np.any(a >= len(d)) or np.any(b >= len(d)):
            raise IndexError("簇内样本索引超出距离矩阵范围")
        return a, b, d[np.ix_(a, b)]

    def _single_linkage_distance(self, cluster1, cluster2, dist_matrix):
        """簇间最小样本距离。"""
        _, _, block = self._validate_pair(cluster1, cluster2, dist_matrix)
        return float(np.min(block))

    def _complete_linkage_distance(self, cluster1, cluster2, dist_matrix):
        """簇间最大样本距离。"""
        _, _, block = self._validate_pair(cluster1, cluster2, dist_matrix)
        return float(np.max(block))

    def _average_linkage_distance(self, cluster1, cluster2, dist_matrix):
        """所有跨簇样本对距离的算术平均值（UPGMA）。"""
        _, _, block = self._validate_pair(cluster1, cluster2, dist_matrix)
        return float(np.mean(block))

    def _fit_tree(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 1:
            raise ValueError("X 必须是至少含两个样本、一个特征的二维矩阵")
        if not np.isfinite(X).all():
            raise ValueError("X 含 NaN 或无穷值")
        n = len(X)
        delta = X[:, None, :] - X[None, :, :]
        initial = np.sqrt(np.einsum("ijk,ijk->ij", delta, delta))
        del delta

        active = set(range(n))
        sizes = {i: 1 for i in range(n)}
        distances: dict[tuple[int, int], float] = {}
        heap: list[tuple[float, int, int]] = []
        for i in range(n - 1):
            for j in range(i + 1, n):
                value = float(initial[i, j])
                distances[(i, j)] = value
                heap.append((value, i, j))
        del initial
        heapq.heapify(heap)

        children = np.empty((n - 1, 2), dtype=np.int64)
        heights = np.empty(n - 1, dtype=float)
        merge_sizes = np.empty(n - 1, dtype=np.int64)

        for step in range(n - 1):
            while heap:
                distance, left, right = heapq.heappop(heap)
                if left in active and right in active:
                    break
            else:
                raise RuntimeError("距离堆提前耗尽，无法完成凝聚过程")

            new_id = n + step
            children[step] = (left, right)
            heights[step] = distance
            new_size = sizes[left] + sizes[right]
            merge_sizes[step] = new_size

            others = active - {left, right}
            for other in others:
                d_left = distances[(min(left, other), max(left, other))]
                d_right = distances[(min(right, other), max(right, other))]
                if self.linkage == "single":
                    updated = min(d_left, d_right)
                elif self.linkage == "complete":
                    updated = max(d_left, d_right)
                else:
                    updated = (sizes[left] * d_left + sizes[right] * d_right) / new_size
                key = (min(new_id, other), max(new_id, other))
                distances[key] = float(updated)
                heapq.heappush(heap, (float(updated), key[0], key[1]))

            active.remove(left)
            active.remove(right)
            active.add(new_id)
            sizes[new_id] = new_size

        self.children_ = children
        self.distances_ = heights
        self.sizes_ = merge_sizes
        self.n_features_in_ = X.shape[1]
        return self

    def cut_tree(self, n_clusters: int) -> np.ndarray:
        """按前 n-k 次合并切分树，输出每个样本的簇编号。"""
        if self.children_ is None:
            raise RuntimeError("请先调用 fit")
        n = len(self.children_) + 1
        k = int(n_clusters)
        if not 1 <= k <= n:
            raise ValueError(f"n_clusters 必须在 1 到 {n} 之间")
        parent = np.arange(2 * n - 1, dtype=np.int64)
        minimum_leaf = np.full(2 * n - 1, n, dtype=np.int64)
        minimum_leaf[:n] = np.arange(n)

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return int(x)

        for i, (left, right) in enumerate(self.children_[: n - k]):
            left_root, right_root = find(int(left)), find(int(right))
            new_id = n + i
            parent[left_root] = new_id
            parent[right_root] = new_id
            parent[new_id] = new_id
            minimum_leaf[new_id] = min(minimum_leaf[left_root], minimum_leaf[right_root])

        roots = np.array([find(i) for i in range(n)], dtype=np.int64)
        unique_roots = sorted(np.unique(roots), key=lambda root: minimum_leaf[root])
        root_to_label = {int(root): label for label, root in enumerate(unique_roots)}
        return np.array([root_to_label[int(root)] for root in roots], dtype=np.int64)

    def fit(self, X):
        X = np.asarray(X)
        if not 1 <= self.n_clusters <= len(X):
            raise ValueError("n_clusters 必须在 1 到样本数之间")
        self._fit_tree(X)
        self.labels_ = self.cut_tree(self.n_clusters)
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_


def generate_blobs(n_samples: int = 450, random_state: int = 42):
    """生成三个具有适度重叠的二维高斯簇。"""
    centers = np.array([[-3.0, 0.0], [3.0, 0.0], [0.0, 4.0]])
    return make_blobs(n_samples=n_samples, centers=centers, cluster_std=1.3,
                      n_features=2, random_state=random_state)


def generate_moons_data(n_samples: int = 400, noise: float = 0.10, random_state: int = 0):
    """生成非凸月牙数据，并施加模板中的轻微纵向错开。"""
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
    X = X.copy()
    X[y == 0, 1] += 0.3
    X[y == 1, 1] -= 0.3
    return X, y


def evaluate(X, truth, labels):
    k = int(np.unique(labels).size)
    return {
        "n_clusters": k,
        "ari": float(adjusted_rand_score(truth, labels)),
        "silhouette": float(silhouette_score(X, labels)) if 1 < k < len(X) else float("nan"),
        "cluster_sizes": [int(np.sum(labels == c)) for c in np.unique(labels)],
    }


def save_csv(path: Path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_comparison(X, truth, labels, dataset_name, linkage, metrics, output: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), constrained_layout=True)
    palette = plt.get_cmap("tab10")
    axes[0].scatter(X[:, 0], X[:, 1], s=22, alpha=.78, color="#738392",
                    edgecolors="white", linewidths=.25)
    for group in np.unique(labels):
        mask = labels == group
        axes[1].scatter(X[mask, 0], X[mask, 1], s=22, alpha=.82,
                        color=palette(int(group)), label=f"Cluster {group + 1}",
                        edgecolors="white", linewidths=.25)
    axes[0].set_title("Original data (unlabeled)")
    axes[1].set_title(f"{LINKAGE_EN[linkage]} linkage, k={metrics['n_clusters']}")
    for ax in axes:
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        ax.grid(True, alpha=.22)
        ax.set_aspect("equal", adjustable="datalim")
    axes[1].legend(frameon=True, fontsize=8, loc="best")
    fig.suptitle(f"{dataset_name}: clustering result  |  ARI={metrics['ari']:.3f}, "
                 f"silhouette={metrics['silhouette']:.3f}", fontsize=12)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_comparison_grid(X, truth, trees, dataset_name, output: Path, k=3):
    """在同一坐标尺度下并列展示三种链接方法的聚类结果。"""
    fig, axes = plt.subplots(3, 2, figsize=(11, 12), constrained_layout=True)
    palette = plt.get_cmap("tab10")
    for row, linkage in enumerate(LINKAGES):
        labels = trees[linkage].cut_tree(k)
        score = evaluate(X, truth, labels)
        axes[row, 0].scatter(X[:, 0], X[:, 1], s=14, alpha=.75,
                             color="#738392", edgecolors="none")
        for group in np.unique(labels):
            mask = labels == group
            axes[row, 1].scatter(X[mask, 0], X[mask, 1], s=14, alpha=.78,
                                 color=palette(int(group)), edgecolors="none")
        axes[row, 0].set_title("Original data (unlabeled)" if row == 0 else "")
        axes[row, 1].set_title(f"{LINKAGE_EN[linkage]} linkage  |  "
                               f"ARI={score['ari']:.3f}, silhouette={score['silhouette']:.3f}")
        for ax in axes[row]:
            ax.set_xlabel("Feature 1")
            ax.set_ylabel("Feature 2")
            ax.grid(True, alpha=.2)
            ax.set_aspect("equal", adjustable="datalim")
    fig.suptitle(f"Three linkage strategies on {dataset_name} data (k={k})", fontsize=13)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def compare_boundary_assignments(X, truth, trees, output_dir):
    """置换对齐簇编号，再比较全链接与平均链接的样本归属。"""
    complete = trees["complete"].cut_tree(3)
    average = trees["average"].cut_tree(3)
    candidates = [np.asarray(p)[average] for p in permutations(range(3))]
    aligned = min(candidates, key=lambda a: int(np.sum(a != complete)))
    changed = aligned != complete
    rows = [{"sample_index": i, "feature_1": float(x[0]), "feature_2": float(x[1]),
             "reference_label": int(truth[i]), "complete_label": int(complete[i]),
             "aligned_average_label": int(aligned[i]), "different": int(changed[i])}
            for i, x in enumerate(X)]
    save_csv(output_dir / "blobs_boundary_assignments.csv", rows)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), constrained_layout=True)
    for ax, labels, title in zip(axes, (complete, aligned), ("Complete", "Average (aligned colors)")):
        ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", vmin=0, vmax=9,
                   s=23, alpha=.75, edgecolors="none")
        ax.scatter(X[changed, 0], X[changed, 1], s=57, facecolors="none",
                   edgecolors="#222222", linewidths=.85, label="Different assignment")
        ax.set_title(title)
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle(f"Blobs boundary comparison: {int(changed.sum())}/{len(X)} assignments differ", fontsize=12)
    fig.savefig(output_dir / "blobs_boundary_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    contingency = np.zeros((3, 3), dtype=int)
    np.add.at(contingency, (complete, aligned), 1)
    return {"n_different": int(changed.sum()), "n_samples": len(X),
            "contingency": contingency.tolist(),
            "partition_ari": float(adjusted_rand_score(complete, aligned))}


def plot_k_grid(X, truth, trees, dataset_name, output: Path):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    palette = plt.get_cmap("tab10")
    for ax, k in zip(axes.flat, K_VALUES):
        labels = trees["average"].cut_tree(k)
        scores = evaluate(X, truth, labels)
        for cluster in np.unique(labels):
            mask = labels == cluster
            ax.scatter(X[mask, 0], X[mask, 1], s=17, alpha=.8,
                       color=palette(int(cluster)), edgecolors="white", linewidths=.2)
        ax.set_title(f"Average linkage, k={k}  |  ARI={scores['ari']:.3f}, "
                     f"silhouette={scores['silhouette']:.3f}")
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        ax.grid(True, alpha=.22)
        ax.set_aspect("equal", adjustable="datalim")
    fig.suptitle(f"Effect of the requested cluster count: {dataset_name}", fontsize=13)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_sensitivity(all_results, output: Path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), constrained_layout=True)
    for row, dataset in enumerate(("blobs", "moons")):
        for linkage in LINKAGES:
            records = [r for r in all_results if r["dataset"] == dataset and r["linkage"] == linkage]
            records.sort(key=lambda r: r["k"])
            axes[row, 0].plot([r["k"] for r in records], [r["ari"] for r in records],
                              "o-", linewidth=2, label=LINKAGE_EN[linkage])
            axes[row, 1].plot([r["k"] for r in records], [r["silhouette"] for r in records],
                              "o-", linewidth=2, label=LINKAGE_EN[linkage])
        axes[row, 0].set_title(f"{dataset}: ARI vs k")
        axes[row, 1].set_title(f"{dataset}: silhouette vs k")
        for ax in axes[row]:
            ax.set_xlabel("Number of clusters k")
            ax.set_xticks(K_VALUES)
            ax.grid(True, alpha=.25)
            ax.legend()
    axes[0, 0].set_ylabel("Adjusted Rand index")
    axes[1, 0].set_ylabel("Adjusted Rand index")
    axes[0, 1].set_ylabel("Silhouette coefficient")
    axes[1, 1].set_ylabel("Silhouette coefficient")
    fig.suptitle("Clustering quality as the requested cluster count changes", fontsize=13)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_merge_heights(trees, dataset_name, output: Path):
    fig, ax = plt.subplots(figsize=(8.8, 4.8), constrained_layout=True)
    for linkage in LINKAGES:
        height = trees[linkage].distances_
        ax.plot(np.arange(1, len(height) + 1), height, linewidth=1.8,
                label=LINKAGE_EN[linkage])
    ax.set_xlabel("Merge step")
    ax.set_ylabel("Distance at merge")
    ax.set_title(f"Agglomeration merge distances: {dataset_name}")
    ax.grid(True, alpha=.25)
    ax.legend()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_runtime(rows, output: Path):
    fig, ax = plt.subplots(figsize=(8.2, 4.8), constrained_layout=True)
    for linkage in LINKAGES:
        selected = sorted((r for r in rows if r["linkage"] == linkage), key=lambda r: r["n_samples"])
        medians = np.array([r["median_seconds"] for r in selected])
        lower = medians - np.array([r["min_seconds"] for r in selected])
        upper = np.array([r["max_seconds"] for r in selected]) - medians
        ax.errorbar([r["n_samples"] for r in selected], medians,
                    yerr=np.vstack([lower, upper]), fmt="o-", capsize=3,
                    linewidth=2, label=LINKAGE_EN[linkage])
    ax.set_xlabel("Number of samples")
    ax.set_ylabel("Median fit time (seconds)")
    ax.set_title("Runtime scaling on generated three-blob data")
    ax.grid(True, alpha=.25)
    ax.legend()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_experiment(output_dir: Path, benchmark_repeats: int = 3):
    output_dir.mkdir(parents=True, exist_ok=True)
    blobs_X, blobs_y = generate_blobs()
    moons_X, moons_y = generate_moons_data()
    datasets = {"blobs": (blobs_X, blobs_y), "moons": (moons_X, moons_y)}
    all_results, benchmark_rows, trees_by_data = [], [], {}
    summary = {"configuration": {"seed_blobs": 42, "seed_moons": 0,
                                  "n_blobs": len(blobs_X), "n_moons": len(moons_X),
                                  "k_values": list(K_VALUES), "linkages": list(LINKAGES),
                                  "benchmark_repeats": benchmark_repeats},
               "datasets": {}}

    for dataset_name, (X, truth) in datasets.items():
        trees = {}
        summary["datasets"][dataset_name] = {"n_samples": len(X), "n_features": X.shape[1],
                                              "reference_counts": np.bincount(truth).tolist(),
                                              "results": {}}
        for linkage in LINKAGES:
            start = time.perf_counter()
            tree = HierarchicalClustering(n_clusters=3, linkage=linkage).fit(X)
            elapsed = time.perf_counter() - start
            trees[linkage] = tree
            trees_by_data[dataset_name] = trees
            labels = tree.labels_
            score = evaluate(X, truth, labels)
            summary["datasets"][dataset_name]["results"][linkage] = {
                **score, "fit_seconds": elapsed,
            }
            plot_comparison(X, truth, labels, dataset_name, linkage, score,
                            output_dir / f"{dataset_name}_{linkage}_comparison.png")
            for k in K_VALUES:
                cut_labels = tree.cut_tree(k)
                record = {"dataset": dataset_name, "linkage": linkage, "k": k,
                          **evaluate(X, truth, cut_labels)}
                all_results.append(record)
            save_csv(output_dir / f"{dataset_name}_{linkage}_merge_history.csv", [
                {"step": i + 1, "left_cluster": int(pair[0]), "right_cluster": int(pair[1]),
                 "merge_distance": float(tree.distances_[i]), "merged_size": int(tree.sizes_[i])}
                for i, pair in enumerate(tree.children_)
            ])

        plot_k_grid(X, truth, trees, dataset_name,
                    output_dir / f"{dataset_name}_average_linkage_k_grid.png")
        plot_comparison_grid(X, truth, trees, dataset_name,
                             output_dir / f"{dataset_name}_linkage_comparison.png")
        plot_merge_heights(trees, dataset_name, output_dir / f"{dataset_name}_merge_heights.png")
        np.savez_compressed(output_dir / f"{dataset_name}_data.npz", X=X, y=truth)
        if dataset_name == "blobs":
            summary["boundary_comparison"] = compare_boundary_assignments(X, truth, trees, output_dir)
        else:
            summary["moons_k2"] = {method: evaluate(X, truth, trees[method].cut_tree(2))
                                    for method in LINKAGES}
            plot_comparison_grid(X, truth, trees, dataset_name,
                                 output_dir / "moons_linkage_k2_comparison.png", k=2)

    save_csv(output_dir / "k_sensitivity.csv", all_results)
    plot_sensitivity(all_results, output_dir / "k_sensitivity.png")

    for n_samples in (100, 200, 300, 400):
        X, _ = generate_blobs(n_samples=n_samples, random_state=2026 + n_samples)
        for linkage in LINKAGES:
            durations = []
            for _ in range(benchmark_repeats):
                start = time.perf_counter()
                HierarchicalClustering(n_clusters=3, linkage=linkage).fit(X)
                durations.append(time.perf_counter() - start)
            benchmark_rows.append({"n_samples": n_samples, "linkage": linkage,
                                   "repeats": benchmark_repeats,
                                   "median_seconds": float(np.median(durations)),
                                   "min_seconds": float(np.min(durations)),
                                   "max_seconds": float(np.max(durations))})
    save_csv(output_dir / "runtime_benchmark.csv", benchmark_rows)
    plot_runtime(benchmark_rows, output_dir / "runtime_benchmark.png")

    (output_dir / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    return summary, all_results, benchmark_rows


def main():
    parser = argparse.ArgumentParser(description="运行实验五层次聚类实验")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "outputs",
                        help="结果目录，默认是脚本同目录下的 outputs")
    parser.add_argument("--benchmark-repeats", type=int, default=3,
                        help="性能计时重复次数，取中位数作为结果")
    args = parser.parse_args()
    if args.benchmark_repeats < 1:
        parser.error("--benchmark-repeats 必须大于等于 1")
    summary, rows, benchmark = run_experiment(args.output, args.benchmark_repeats)
    print("实验五完成。三种链接均通过自实现层次聚类树计算。")
    for dataset, result in summary["datasets"].items():
        print(f"\n[{dataset}] n={result['n_samples']}")
        for linkage, metric in result["results"].items():
            print(f"{LINKAGE_CN[linkage]:<6} k=3  ARI={metric['ari']:.4f}  "
                  f"Silhouette={metric['silhouette']:.4f}  "
                  f"time={metric['fit_seconds']:.3f}s")
    print(f"\nk敏感性记录: {len(rows)} 行；计时记录: {len(benchmark)} 行")
    print(f"结果目录: {args.output.resolve()}")


if __name__ == "__main__":
    main()
