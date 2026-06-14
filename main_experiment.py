# -*- coding: utf-8 -*-
"""
main_experiment.py
-------------------
clickstream_log.csv(50만 행)을 한 줄씩(스트림) 읽으며

  1) Ground Truth  : set(item_id), Counter(item_id), set(user_id)  (전체 저장)
  2) Streaming     : Bloom Filter / Count-Min Sketch / HyperLogLog (고정 크기 저장)

두 방식을 각각 실행하여 정확도·메모리·처리시간을 비교하고,
파라미터(비트 배열 크기·해시 개수, width·depth, bucket 수)를 바꿔가며
trade-off를 분석한다. 결과는 outputs/results.json 및 outputs/*.png 로 저장된다.
"""

import csv
import gc
import hashlib
import json
import os
import time
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pympler import asizeof

from sketches import BloomFilter, CountMinSketch, HyperLogLog, double_hash

DATA_PATH = "clickstream_log.csv"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

N_ITEMS_HELD_OUT = 4000
HELD_OUT_ITEM_IDS = [f"item_{i:05d}" for i in range(8001, 8001 + N_ITEMS_HELD_OUT)]

# 기본(default) 파라미터 - STEP 03/06 정확도·메모리·시간 비교에 사용
DEFAULT_BLOOM_BITS = 1 << 18      # 262,144 bits = 32 KB
DEFAULT_BLOOM_HASHES = 4
DEFAULT_CMS_WIDTH = 2000
DEFAULT_CMS_DEPTH = 4
DEFAULT_HLL_P = 14                 # 2^14 = 16,384 registers


def stream_rows(path):
    """CSV를 한 줄씩 읽는 제너레이터 (전체를 메모리에 올리지 않음)"""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            yield row["user_id"], row["item_id"]


# ---------------------------------------------------------------------------
# 1. Ground Truth 계산 (전체 저장 방식)
# ---------------------------------------------------------------------------
def run_ground_truth():
    print("=== Ground Truth 계산 (set / Counter, 전체 저장) ===")
    gc.collect()
    item_set = set()
    item_counter = Counter()
    user_set = set()

    t0 = time.perf_counter()
    n = 0
    for user_id, item_id in stream_rows(DATA_PATH):
        item_set.add(item_id)
        item_counter[item_id] += 1
        user_set.add(user_id)
        n += 1
    elapsed = time.perf_counter() - t0

    mem_item_set = asizeof.asizeof(item_set)
    mem_counter = asizeof.asizeof(item_counter)
    mem_user_set = asizeof.asizeof(user_set)
    total_mem = mem_item_set + mem_counter + mem_user_set

    print(f"처리 레코드 수: {n:,}")
    print(f"처리 시간: {elapsed:.3f}초 ({n/elapsed:,.0f} records/sec)")
    print(f"메모리: item_set={mem_item_set/1024:.1f}KB, "
          f"item_counter={mem_counter/1024:.1f}KB, user_set={mem_user_set/1024:.1f}KB, "
          f"합계={total_mem/1024:.1f}KB")
    print(f"고유 item 수: {len(item_set)}, 고유 user 수: {len(user_set)}")

    return {
        "n_records": n,
        "elapsed_sec": elapsed,
        "throughput_rps": n / elapsed,
        "memory_bytes": {
            "item_set": mem_item_set,
            "item_counter": mem_counter,
            "user_set": mem_user_set,
            "total": total_mem,
        },
        "n_unique_items": len(item_set),
        "n_unique_users": len(user_set),
    }, item_set, item_counter, user_set


# ---------------------------------------------------------------------------
# 2. Streaming 알고리즘 실행 (고정 크기 저장 방식)
# ---------------------------------------------------------------------------
def run_streaming(bloom_bits=DEFAULT_BLOOM_BITS, bloom_hashes=DEFAULT_BLOOM_HASHES,
                   cms_width=DEFAULT_CMS_WIDTH, cms_depth=DEFAULT_CMS_DEPTH, hll_p=DEFAULT_HLL_P,
                   verbose=True):
    if verbose:
        print(f"\n=== Streaming 알고리즘 실행 "
              f"(Bloom: {bloom_bits}bits/{bloom_hashes}hash, "
              f"CMS: {cms_width}x{cms_depth}, HLL: p={hll_p}) ===")
    gc.collect()
    bf = BloomFilter(bloom_bits, bloom_hashes)
    cms = CountMinSketch(cms_width, cms_depth)
    hll = HyperLogLog(hll_p)

    t0 = time.perf_counter()
    n = 0
    for user_id, item_id in stream_rows(DATA_PATH):
        h1, h2 = double_hash(item_id)
        bf.add_hash(h1, h2)
        cms.add_hash(h1, h2)

        uh1, _ = double_hash(user_id)
        hll.add_hash(uh1 & ((1 << 64) - 1))
        n += 1
    elapsed = time.perf_counter() - t0

    total_mem = bf.memory_bytes + cms.memory_bytes + hll.memory_bytes

    if verbose:
        print(f"처리 레코드 수: {n:,}")
        print(f"처리 시간: {elapsed:.3f}초 ({n/elapsed:,.0f} records/sec)")
        print(f"메모리: BloomFilter={bf.memory_bytes/1024:.2f}KB, "
              f"CMS={cms.memory_bytes/1024:.2f}KB, HLL={hll.memory_bytes/1024:.2f}KB, "
              f"합계={total_mem/1024:.2f}KB")

    result = {
        "n_records": n,
        "elapsed_sec": elapsed,
        "throughput_rps": n / elapsed,
        "memory_bytes": {
            "bloom_filter": bf.memory_bytes,
            "count_min_sketch": cms.memory_bytes,
            "hyperloglog": hll.memory_bytes,
            "total": total_mem,
        },
        "params": {
            "bloom_bits": bloom_bits, "bloom_hashes": bloom_hashes,
            "cms_width": cms_width, "cms_depth": cms_depth, "hll_p": hll_p,
        },
    }
    return result, bf, cms, hll


# ---------------------------------------------------------------------------
# 3. 정확도 평가
# ---------------------------------------------------------------------------
def evaluate_bloom(bf, item_set):
    # (1) 실제로 등장한 item -> 반드시 True여야 함 (false negative 없음 검증)
    fn = 0
    for item in item_set:
        h1, h2 = double_hash(item)
        if not bf.contains_hash(h1, h2):
            fn += 1

    # (2) 한 번도 등장하지 않은 held-out item -> False Positive Rate 측정
    fp = 0
    for item in HELD_OUT_ITEM_IDS:
        h1, h2 = double_hash(item)
        if bf.contains_hash(h1, h2):
            fp += 1
    empirical_fpr = fp / len(HELD_OUT_ITEM_IDS)
    theoretical_fpr = BloomFilter.theoretical_fpr(len(item_set), bf.size_bits, bf.num_hashes)

    return {
        "n_seen_items": len(item_set),
        "false_negatives": fn,
        "n_held_out_tested": len(HELD_OUT_ITEM_IDS),
        "false_positives": fp,
        "empirical_fpr": empirical_fpr,
        "theoretical_fpr": float(theoretical_fpr),
    }


def evaluate_cms(cms, item_counter):
    rel_errors = []
    abs_errors = []
    for item, true_count in item_counter.items():
        h1, h2 = double_hash(item)
        est = cms.estimate_hash(h1, h2)
        abs_errors.append(est - true_count)
        rel_errors.append((est - true_count) / true_count)

    rel_errors = np.array(rel_errors)
    abs_errors = np.array(abs_errors)

    # 상위 20개 빈도 항목에 대한 오차
    top20 = item_counter.most_common(20)
    top20_rel_errors = []
    for item, true_count in top20:
        h1, h2 = double_hash(item)
        est = cms.estimate_hash(h1, h2)
        top20_rel_errors.append((est - true_count) / true_count)

    return {
        "n_unique_items": len(item_counter),
        "mean_rel_error": float(np.mean(rel_errors)),
        "median_rel_error": float(np.median(rel_errors)),
        "max_rel_error": float(np.max(rel_errors)),
        "mean_abs_error": float(np.mean(abs_errors)),
        "frac_exact": float(np.mean(rel_errors == 0)),
        "top20_mean_rel_error": float(np.mean(top20_rel_errors)),
        "all_rel_errors": rel_errors.tolist(),
    }


def evaluate_hll(hll, user_set):
    true_count = len(user_set)
    est = hll.estimate()
    rel_error = (est - true_count) / true_count
    return {
        "true_count": true_count,
        "estimate": float(est),
        "rel_error": float(rel_error),
        "abs_error": float(est - true_count),
    }


# ---------------------------------------------------------------------------
# 4. 파라미터 비교 실험 (가산점 +3)
#    이미 계산해 둔 (h1,h2)/64bit 해시값을 numpy 배열로 캐싱하여,
#    동일 데이터에 대해 파라미터만 바꿔 재실행할 때 해시 재계산 비용을 줄인다.
# ---------------------------------------------------------------------------
def build_hash_arrays():
    print("\n=== 파라미터 비교 실험을 위한 해시값 사전 계산 ===")
    item_hash_cache = {}
    user_hash_cache = {}
    h1_list, h2_list, uh_list = [], [], []
    t0 = time.perf_counter()
    for user_id, item_id in stream_rows(DATA_PATH):
        if item_id not in item_hash_cache:
            item_hash_cache[item_id] = double_hash(item_id)
        if user_id not in user_hash_cache:
            uh1, _ = double_hash(user_id)
            user_hash_cache[user_id] = uh1 & ((1 << 64) - 1)
        h1, h2 = item_hash_cache[item_id]
        h1_list.append(h1)
        h2_list.append(h2)
        uh_list.append(user_hash_cache[user_id])
    print(f"해시 사전 계산 완료 ({time.perf_counter()-t0:.2f}초, "
          f"고유 item {len(item_hash_cache)}개, 고유 user {len(user_hash_cache)}개)")
    return np.array(h1_list, dtype=np.uint64), np.array(h2_list, dtype=np.uint64), np.array(uh_list, dtype=np.uint64)


def sweep_bloom(h1_arr, h2_arr, item_set):
    print("\n--- Bloom Filter 파라미터 스윕 ---")
    results = []
    n_items = len(item_set)
    item_h1h2 = [double_hash(it) for it in item_set]
    held_out_h1h2 = [double_hash(it) for it in HELD_OUT_ITEM_IDS]

    for size_bits in [1 << 12, 1 << 14, 1 << 16, 1 << 18, 1 << 20]:
        for num_hashes in [2, 4, 8]:
            bf = BloomFilter(size_bits, num_hashes)
            for h1, h2 in item_h1h2:
                bf.add_hash(h1, h2)
            fp = sum(1 for h1, h2 in held_out_h1h2 if bf.contains_hash(h1, h2))
            fpr = fp / len(held_out_h1h2)
            theo = BloomFilter.theoretical_fpr(n_items, size_bits, num_hashes)
            results.append({
                "size_bits": size_bits, "num_hashes": num_hashes,
                "memory_kb": bf.memory_bytes / 1024,
                "empirical_fpr": fpr, "theoretical_fpr": float(theo),
            })
            print(f"  size_bits={size_bits:>7} hashes={num_hashes} "
                  f"-> FPR={fpr:.5f} (theory={theo:.5f}) mem={bf.memory_bytes/1024:.1f}KB")
    return results


def sweep_cms(h1_arr, h2_arr, item_counter):
    print("\n--- Count-Min Sketch 파라미터 스윕 ---")
    results = []
    items_h1h2 = {it: double_hash(it) for it in item_counter}

    for width in [200, 500, 1000, 2000, 5000]:
        for depth in [2, 4, 6]:
            cms = CountMinSketch(width, depth)
            # 전체 스트림 순서대로 삽입
            for h1, h2 in zip(h1_arr.tolist(), h2_arr.tolist()):
                cms.add_hash(h1, h2)
            rel_errors = []
            for item, true_count in item_counter.items():
                h1, h2 = items_h1h2[item]
                est = cms.estimate_hash(h1, h2)
                rel_errors.append((est - true_count) / true_count)
            rel_errors = np.array(rel_errors)
            results.append({
                "width": width, "depth": depth,
                "memory_kb": cms.memory_bytes / 1024,
                "mean_rel_error": float(np.mean(rel_errors)),
                "max_rel_error": float(np.max(rel_errors)),
            })
            print(f"  width={width:>5} depth={depth} "
                  f"-> mean_err={np.mean(rel_errors):.4f} max_err={np.max(rel_errors):.4f} "
                  f"mem={cms.memory_bytes/1024:.2f}KB")
    return results


def sweep_hll(uh_arr, user_set):
    print("\n--- HyperLogLog 파라미터 스윕 ---")
    results = []
    true_count = len(user_set)
    for p in [6, 8, 10, 12, 14, 16]:
        hll = HyperLogLog(p)
        for h in uh_arr.tolist():
            hll.add_hash(h)
        est = hll.estimate()
        rel_error = (est - true_count) / true_count
        results.append({
            "p": p, "m_registers": hll.m,
            "memory_kb": hll.memory_bytes / 1024,
            "estimate": float(est), "true_count": true_count,
            "rel_error": float(rel_error),
        })
        print(f"  p={p:>2} (m={hll.m:>6}) -> est={est:>10.1f} true={true_count} "
              f"err={rel_error*100:>6.2f}% mem={hll.memory_bytes/1024:.2f}KB")
    return results


# ---------------------------------------------------------------------------
# 5. 시각화
# ---------------------------------------------------------------------------
def make_plots(bloom_sweep, cms_sweep, hll_sweep, cms_eval, gt_result, st_result):
    # (1) Bloom: size_bits vs FPR, line per num_hashes
    plt.figure(figsize=(6, 4.5))
    fpr_floor = 0.5 / N_ITEMS_HELD_OUT  # FPR=0 (관측된 FP 0건)을 로그축에 표시하기 위한 하한값
    for k in [2, 4, 8]:
        xs = [r["size_bits"] for r in bloom_sweep if r["num_hashes"] == k]
        ys = [max(r["empirical_fpr"], fpr_floor) for r in bloom_sweep if r["num_hashes"] == k]
        plt.plot(xs, ys, marker="o", label=f"k={k}")
    plt.axhline(fpr_floor, color="grey", linestyle="--", linewidth=0.8)
    plt.text(bloom_sweep[0]["size_bits"], fpr_floor * 1.15, "FPR=0 (no FP observed)", fontsize=8, color="grey")
    plt.xscale("log", base=2)
    plt.yscale("log")
    plt.xlabel("Bit array size (bits, log2 scale)")
    plt.ylabel("Empirical False Positive Rate (log scale)")
    plt.title("Bloom Filter: Size vs FPR")
    plt.legend(title="hash count (k)")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/bloom_fpr_vs_size.png", dpi=120)
    plt.close()

    # (2) CMS: width vs mean relative error, line per depth
    plt.figure(figsize=(6, 4.5))
    for d in [2, 4, 6]:
        xs = [r["width"] for r in cms_sweep if r["depth"] == d]
        ys = [r["mean_rel_error"] for r in cms_sweep if r["depth"] == d]
        plt.plot(xs, ys, marker="o", label=f"depth={d}")
    plt.xlabel("Width")
    plt.ylabel("Mean Relative Error (log scale)")
    plt.yscale("log")
    plt.title("Count-Min Sketch: Width vs Mean Relative Error")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/cms_error_vs_width.png", dpi=120)
    plt.close()

    # (3) HLL: p vs relative error (+ memory on secondary axis)
    fig, ax1 = plt.subplots(figsize=(6, 4.5))
    ps = [r["p"] for r in hll_sweep]
    errs = [abs(r["rel_error"]) * 100 for r in hll_sweep]
    mems = [r["memory_kb"] for r in hll_sweep]
    ax1.plot(ps, errs, marker="o", color="indianred", label="|relative error| (%)")
    ax1.set_xlabel("p (registers = 2^p)")
    ax1.set_ylabel("|Relative Error| (%)", color="indianred")
    ax2 = ax1.twinx()
    ax2.plot(ps, mems, marker="s", color="steelblue", label="memory (KB)")
    ax2.set_ylabel("Memory (KB)", color="steelblue")
    plt.title("HyperLogLog: Precision(p) vs Error & Memory")
    fig.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/hll_error_vs_p.png", dpi=120)
    plt.close()

    # (4) CMS error distribution histogram
    plt.figure(figsize=(6, 4.5))
    plt.hist(cms_eval["all_rel_errors"], bins=50, color="steelblue")
    plt.xlabel("Relative Error")
    plt.ylabel("Frequency (item count)")
    plt.title(f"Count-Min Sketch ({DEFAULT_CMS_WIDTH}x{DEFAULT_CMS_DEPTH}) Relative Error Distribution")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/cms_error_histogram.png", dpi=120)
    plt.close()

    # (5) Memory comparison bar chart
    plt.figure(figsize=(6, 4.5))
    labels = ["Ground Truth\n(set+Counter+set)", "Streaming\n(Bloom+CMS+HLL)"]
    values = [gt_result["memory_bytes"]["total"] / 1024, st_result["memory_bytes"]["total"] / 1024]
    bars = plt.bar(labels, values, color=["indianred", "steelblue"])
    plt.ylabel("Memory (KB)")
    plt.yscale("log")
    plt.title("Memory Usage: Ground Truth vs Streaming Algorithms")
    for b, v in zip(bars, values):
        plt.text(b.get_x() + b.get_width() / 2, v, f"{v:,.1f} KB", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/memory_comparison.png", dpi=120)
    plt.close()

    # (6) Time / throughput comparison bar chart
    plt.figure(figsize=(7, 4.5))
    labels = ["Ground Truth", "Streaming"]
    values = [gt_result["throughput_rps"], st_result["throughput_rps"]]
    bars = plt.bar(labels, values, color=["indianred", "steelblue"])
    plt.ylabel("Throughput (records/sec)")
    plt.title("Processing Throughput: Ground Truth vs Streaming Algorithms")
    for b, v in zip(bars, values):
        plt.text(b.get_x() + b.get_width() / 2, v, f"{v:,.0f}", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/throughput_comparison.png", dpi=120)
    plt.close()

    print("\n시각화 6종 저장 완료 (outputs/*.png)")


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    gt_result, item_set, item_counter, user_set = run_ground_truth()
    st_result, bf, cms, hll = run_streaming()

    bloom_eval = evaluate_bloom(bf, item_set)
    cms_eval = evaluate_cms(cms, item_counter)
    hll_eval = evaluate_hll(hll, user_set)

    print("\n=== 정확도 평가 (기본 파라미터) ===")
    print("Bloom Filter:", {k: v for k, v in bloom_eval.items()})
    print("Count-Min Sketch:", {k: v for k, v in cms_eval.items() if k != "all_rel_errors"})
    print("HyperLogLog:", hll_eval)

    h1_arr, h2_arr, uh_arr = build_hash_arrays()
    bloom_sweep = sweep_bloom(h1_arr, h2_arr, item_set)
    cms_sweep = sweep_cms(h1_arr, h2_arr, item_counter)
    hll_sweep = sweep_hll(uh_arr, user_set)

    make_plots(bloom_sweep, cms_sweep, hll_sweep, cms_eval, gt_result, st_result)

    summary = {
        "ground_truth": gt_result,
        "streaming": st_result,
        "bloom_eval": bloom_eval,
        "cms_eval": {k: v for k, v in cms_eval.items() if k != "all_rel_errors"},
        "hll_eval": hll_eval,
        "bloom_sweep": bloom_sweep,
        "cms_sweep": cms_sweep,
        "hll_sweep": hll_sweep,
    }
    with open(f"{OUTPUT_DIR}/results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 오차 분포는 별도 파일로 저장 (용량이 커서 results.json에서는 제외)
    with open(f"{OUTPUT_DIR}/cms_rel_errors.json", "w", encoding="utf-8") as f:
        json.dump(cms_eval["all_rel_errors"], f)

    print("\n=== 전체 실험 종료 (outputs/results.json 저장 완료) ===")
