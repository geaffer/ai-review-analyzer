import os
from pathlib import Path

# Project Root
BASE_DIR = Path(__file__).resolve().parent.parent

# Data Paths
DATA_DIR = BASE_DIR / "data"
LEXICON_PATH = DATA_DIR / "review_lexicon.csv"
SAMPLE_REVIEWS_PATH = DATA_DIR / "sample_reviews.csv"

# Large-scale Processing Paths
RAW_DATA_DIR = DATA_DIR / "raw"
TEMP_DIR = DATA_DIR / "temp"
PROCESSED_DIR = DATA_DIR / "processed"
FINAL_OUTPUT_PATH = PROCESSED_DIR / "final_results.parquet"
SUMMARY_STATS_PATH = PROCESSED_DIR / "summary_stats.json"

# Batch Settings
CHUNK_SIZE = 1000         # 한 번에 메모리에 올릴 리뷰 수 (테스트를 위해 작게 설정 가능)
HF_BATCH_SIZE = 32        # 모델 추론 시 묶음 단위
SAMPLE_SIZE = 5000        # 대시보드 미리보기용 샘플 수

# Sentiment Settings
SENTIMENT_THRESHOLD = 0.5
LEXICON_OVERRIDE = True

# Categories (사전 기반으로 동적 생성되지만 기본 리스트 유지 가능)
CATEGORIES = [
    "효능/효과", "사용감/제형", "색상/톤", "향/색상", "배송/포장", "가성비/가격", "기타"
]
