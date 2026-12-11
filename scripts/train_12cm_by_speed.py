# -*- coding: utf-8 -*-
"""12cm 按转速(h/m/l)细分工况训练 IsolationForest。

hmlo 数据(混合转速)用"已知转速平均频谱模板匹配"判定每个样本的转速，
单转速 zip 直接按文件名取标签。同时保留全量混合模型与直方图。
"""
import os
import re
import zipfile
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
import joblib

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
MODELS_DIR = os.path.join(ROOT_DIR, "models")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
DATA_ROOT = os.path.join(os.path.expanduser("~"), "Desktop", "cooling-fan-main", "DATA")
N_POINTS = 512
SPEEDS = ("h", "m", "l", "o")
ENVS = ("silentA", "silentB", "noisy")

PAIR_RE = re.compile(r"(\d+),\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")


def parse_text(content):
    values = [float(v) for _, v in PAIR_RE.findall(content)]
    return values if len(values) == N_POINTS else None


def read_zip(path):
    rows = []
    with zipfile.ZipFile(path) as zf:
        for n in sorted(x for x in zf.namelist()
                        if x.lower().endswith((".csv", ".txt")) and not x.endswith("/")):
            v = parse_text(zf.read(n).decode("utf-8", errors="ignore"))
            if v is None:
                print(f"  [警告] 跳过 {os.path.basename(path)}!{n}: 点数 != {N_POINTS}")
            else:
                rows.append(v)
    return np.asarray(rows, dtype=float)


def norm_rows(x):
    x = x - x.mean(axis=1, keepdims=True)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


def build_templates(single):
    return {s: norm_rows(single[s]).mean(axis=0) for s in SPEEDS}


def classify(x, templates):
    xn = norm_rows(x)
    scores = np.stack([xn @ templates[s] for s in SPEEDS], axis=1)
    idx = scores.argmax(axis=1)
    return [SPEEDS[i] for i in idx]


def load_single_speed():
    single = {s: [] for s in SPEEDS}
    for s in SPEEDS:
        for env in ENVS:
            p = os.path.join(DATA_ROOT, f"12cm_{s}_normal_{env}.zip")
            if os.path.exists(p):
                rows = read_zip(p)
                single[s].append(rows)
                print(f"[单转速] {os.path.basename(p)}: {len(rows)} 样本")
    return {s: np.vstack(v) if v else np.empty((0, N_POINTS)) for s, v in single.items()}


def load_hmlo(pattern):
    pools = []
    for e in sorted(os.listdir(DATA_ROOT)):
        low = e.lower()
        if low.endswith(".zip") and low.startswith(pattern):
            rows = read_zip(os.path.join(DATA_ROOT, e))
            pools.append(rows)
            print(f"[hmlo] {e}: {len(rows)} 样本")
    return np.vstack(pools) if pools else np.empty((0, N_POINTS))


def evaluate_and_save(model, train, test, tag):
    train_scores = model.score_samples(train)
    thresh = float(np.percentile(train_scores, 5))
    print(f"  正常均分={float(train_scores.mean()):.4f}, 5%分位阈值={thresh:.4f}")
    if len(test) == 0:
        print("  无测试样本，跳过直方图")
        return None
    test_scores = model.score_samples(test)
    rate = float((test_scores < thresh).mean())
    print(f"  损伤均分={float(test_scores.mean()):.4f}, 检出率={rate * 100:.2f}% "
          f"(测试 {len(test)} 样本)")

    bins = np.linspace(min(train_scores.min(), test_scores.min()),
                       max(train_scores.max(), test_scores.max()), 50)
    plt.figure(figsize=(9, 5))
    plt.hist(train_scores, bins=bins, alpha=0.65,
             label=f"Normal (n={len(train_scores)}, mean={train_scores.mean():.3f})")
    plt.hist(test_scores, bins=bins, alpha=0.65,
             label=f"Damage (n={len(test_scores)}, mean={test_scores.mean():.3f})")
    plt.axvline(thresh, color="red", linestyle="--", linewidth=1.5,
                label=f"5% threshold={thresh:.3f}")
    plt.xlabel("IsolationForest score (higher = more normal)")
    plt.ylabel("Count")
    plt.title(f"12cm {tag}: normal vs damage score distribution")
    plt.legend()
    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, f"score_12cm_{tag}.png")
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"  直方图: {fig_path}")
    return rate


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"数据根目录: {DATA_ROOT}")
    single = load_single_speed()
    templates = build_templates(single)

    hmlo_normal = load_hmlo("12cm_hmlo_normal")
    hmlo_damage = load_hmlo("12cm_hmlo_damage")
    lab_n = classify(hmlo_normal, templates) if len(hmlo_normal) else []
    lab_d = classify(hmlo_damage, templates) if len(hmlo_damage) else []
    if lab_n:
        print(f"\nhmlo normal 转速分布: {dict(Counter(lab_n))}")
    if lab_d:
        print(f"hmlo damage 转速分布: {dict(Counter(lab_d))}")

    normal_pool = {s: [single[s]] for s in SPEEDS}
    for i, s in enumerate(lab_n):
        normal_pool[s].append(hmlo_normal[i:i + 1])
    damage_pool = {s: [] for s in SPEEDS}
    for i, s in enumerate(lab_d):
        damage_pool[s].append(hmlo_damage[i:i + 1])

    summary = {}
    for s in ("h", "m", "l"):
        train = np.vstack([x for x in normal_pool[s] if len(x)])
        test = (np.vstack(damage_pool[s]) if damage_pool[s]
                else np.empty((0, N_POINTS)))
        print(f"\n=== 12cm_{s} (转速标签) ===")
        print(f"训练集(normal)={len(train)}, 测试集(damage)={len(test)}")
        if len(train) == 0:
            print("  无训练数据，跳过")
            continue
        model = IsolationForest(n_estimators=200, contamination=0.05,
                                random_state=42, n_jobs=-1)
        model.fit(train)
        p = os.path.join(MODELS_DIR, f"model_12cm_{s}.pkl")
        joblib.dump(model, p)
        print(f"  模型已保存: {p}")
        summary[s] = evaluate_and_save(model, train, test, s)

    print("\n=== 汇总: 12cm 各转速检出率 ===")
    for s in ("h", "m", "l"):
        r = summary.get(s)
        print(f"  12cm_{s}: {'%.2f%%' % (r * 100) if r is not None else 'N/A'}")


if __name__ == "__main__":
    main()
