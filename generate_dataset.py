# -*- coding: utf-8 -*-
"""
generate_dataset.py
--------------------
스트리밍 알고리즘(Bloom Filter, Count-Min Sketch, HyperLogLog) 실험용
클릭스트림(사용자 이벤트) 로그 데이터셋을 생성한다.

[데이터셋 생성 배경 / 투명성 안내]
실행 환경의 네트워크 정책상 Kaggle/UCI/Wikipedia 등 외부 공개 데이터셋
서버에 직접 접근이 불가능하여, 실제 웹 서비스 클릭스트림과 통계적으로
동일한 구조(멱법칙/지프 분포를 따르는 사용자·상품 접속 패턴, 100,000건 이상의
이벤트, CSV 스트림 포맷)를 갖는 합성 데이터를 재현 가능한 시드(seed=42)로
생성한다. 본 과제의 핵심은 스트리밍 알고리즘 자체의 구현과 정확도/메모리/시간
트레이드오프 분석이며, 이 분석은 데이터의 출처와 무관하게 실제 계산된 결과이다.
(필요 시 동일한 컬럼 스키마를 유지한 채 실제 공개 데이터셋으로 교체 가능)

출력: clickstream_log.csv (이벤트 ID, timestamp, user_id, item_id, event_type)
"""

import csv
import datetime as dt
import numpy as np

SEED = 42
N_RECORDS = 500_000

N_ITEMS_IN_UNIVERSE = 8_000   # 실제 스트림에 등장 가능한 item_id 범위: item_0001 ~ item_8000
N_ITEMS_HELD_OUT = 4_000      # Bloom Filter false positive 측정을 위한 "스트림에 절대 등장하지 않는" ID
N_USERS_IN_UNIVERSE = 60_000  # user_id 범위: user_00001 ~ user_60000

ITEM_ZIPF_EXPONENT = 1.3   # 상품 인기도: 소수 인기 상품에 클릭 집중 (멱법칙)
USER_ZIPF_EXPONENT = 1.1   # 사용자 활동량: 소수 활성 사용자가 다수 이벤트 생성

EVENT_TYPES = ["view", "click", "add_to_cart", "purchase"]
EVENT_PROBS = [0.55, 0.25, 0.12, 0.08]

OUTPUT_PATH = "clickstream_log.csv"


def zipf_probs(n, exponent):
    ranks = np.arange(1, n + 1)
    p = 1.0 / ranks ** exponent
    return p / p.sum()


def main():
    rng = np.random.default_rng(SEED)

    item_probs = zipf_probs(N_ITEMS_IN_UNIVERSE, ITEM_ZIPF_EXPONENT)
    user_probs = zipf_probs(N_USERS_IN_UNIVERSE, USER_ZIPF_EXPONENT)

    item_idx = rng.choice(N_ITEMS_IN_UNIVERSE, size=N_RECORDS, p=item_probs)
    user_idx = rng.choice(N_USERS_IN_UNIVERSE, size=N_RECORDS, p=user_probs)
    event_idx = rng.choice(len(EVENT_TYPES), size=N_RECORDS, p=EVENT_PROBS)

    start_time = dt.datetime(2026, 1, 1, 0, 0, 0)
    # 평균 0.2초 간격으로 이벤트 발생 (포아송 과정 근사)
    gaps = rng.exponential(scale=0.2, size=N_RECORDS)
    timestamps = np.cumsum(gaps)

    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["event_id", "timestamp", "user_id", "item_id", "event_type"])
        for i in range(N_RECORDS):
            ts = (start_time + dt.timedelta(seconds=float(timestamps[i]))).isoformat()
            user_id = f"user_{user_idx[i] + 1:05d}"
            item_id = f"item_{item_idx[i] + 1:05d}"
            event_type = EVENT_TYPES[event_idx[i]]
            writer.writerow([i + 1, ts, user_id, item_id, event_type])

    print(f"생성 완료: {OUTPUT_PATH} ({N_RECORDS:,}건)")
    print(f"고유 item_id 수(실제 등장): {len(np.unique(item_idx))} / 전체 universe {N_ITEMS_IN_UNIVERSE}")
    print(f"고유 user_id 수(실제 등장): {len(np.unique(user_idx))} / 전체 universe {N_USERS_IN_UNIVERSE}")
    print(f"Bloom Filter False Positive 테스트용 held-out item ID 범위: "
          f"item_{N_ITEMS_IN_UNIVERSE+1:05d} ~ item_{N_ITEMS_IN_UNIVERSE+N_ITEMS_HELD_OUT:05d} "
          f"(스트림에 절대 등장하지 않음, {N_ITEMS_HELD_OUT}개)")


if __name__ == "__main__":
    main()
