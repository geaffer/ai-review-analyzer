import pandas as pd
import os
import logging
import json
import time
from datetime import datetime
from typing import List, Dict, Any, Union
import glob
from config.settings import TEMP_DIR, CHUNK_SIZE, FINAL_OUTPUT_PATH, PROCESSED_DIR, SUMMARY_STATS_PATH
from src.analyzer.ensemble import EnsembleAnalyzer
from src.utils.data_io import load_review_file, infer_column_mapping, normalize_review_dataframe

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BatchProcessor:
    def __init__(self, chunk_size: int = CHUNK_SIZE, custom_lexicon=None):
        self.chunk_size = chunk_size
        self.analyzer = EnsembleAnalyzer(custom_lexicon=custom_lexicon)
        self.analysis_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        for folder in [TEMP_DIR, PROCESSED_DIR]:
            if not os.path.exists(folder): os.makedirs(folder)
        
        # 메타데이터 초기화
        self.metadata = {
            "analyzed_file_name": "",
            "analyzed_file_path": "",
            "analyzed_file_list": [],
            "analysis_timestamp": self.analysis_time,
            "original_row_count": 0,
            "analyzed_row_count": 0,
            "limit": None,
            "chunk_size": chunk_size,
            "total_split_sentences": 0,
            "system_meta_count": 0,
            "excluded_sentence_count": 0,
            "analyzed_sentence_count": 0,
            "unclassified_count": 0,
            "raw_unclassified_rate": 0.0,
            "effective_unclassified_rate": 0.0,
            "total_processing_time_seconds": 0.0,
            "average_reviews_per_second": 0.0,
            "average_sentences_per_second": 0.0
        }

    def process_input(self, input_data: Union[str, pd.DataFrame], mapping: dict = None, limit: int = None):
        logger.info(f"데이터 처리 시작 (limit: {limit})")
        self.metadata["limit"] = limit
        
        try:
            if isinstance(input_data, str):
                self.metadata["analyzed_file_path"] = input_data
                self.metadata["analyzed_file_name"] = os.path.basename(input_data)
                self.metadata["analyzed_file_list"] = [self.metadata["analyzed_file_name"]]
                df = load_review_file(input_data)
            else:
                self.metadata["analyzed_file_name"] = "DataFrame_Upload"
                self.metadata["analyzed_file_list"] = ["DataFrame_Upload"]
                df = input_data
            
            self.metadata["original_row_count"] = len(df)
            if limit:
                df = df.head(limit)
            self.metadata["analyzed_row_count"] = len(df)

            if not mapping: mapping = infer_column_mapping(df)
            
            num_chunks = (len(df) // self.chunk_size) + 1
            for i in range(num_chunks):
                start_idx = i * self.chunk_size
                end_idx = min((i + 1) * self.chunk_size, len(df))
                if start_idx >= end_idx: break
                
                chunk = df.iloc[start_idx:end_idx].copy()
                # 원본 인덱스 유지
                chunk['original_row_index'] = chunk.index
                
                self._process_and_save_chunk(chunk, i, mapping)
            
            logger.info("모든 데이터 처리 완료.")
        except Exception as e:
            logger.error(f"데이터 처리 중 오류 발생: {e}")

    def _process_and_save_chunk(self, chunk: pd.DataFrame, chunk_idx: int, mapping: dict):
        logger.info(f"Chunk {chunk_idx + 1} 분석 중... (크기: {len(chunk)})")
        
        # 컬럼 매핑 및 정규화
        normalized_df = normalize_review_dataframe(chunk, mapping)
        if normalized_df.empty: return

        # 원본 인덱스 복사 (normalize 과정에서 누락될 수 있음)
        if 'original_row_index' in chunk.columns:
            normalized_df['original_row_index'] = chunk['original_row_index'].values

        chunk_results = []
        for _, row in normalized_df.iterrows():
            text = row['review_text']
            
            # 문장 분리 카운트 (순수 텍스트 분리 기준)
            import re
            raw_sents = [s for s in re.split(r'[.!?\n]', str(text)) if s.strip()]
            self.metadata["total_split_sentences"] += len(raw_sents)
            
            # 앙상블 분석
            results = self.analyzer.analyze_review(str(text))
            
            # 리뷰 레벨 메타데이터 추정
            has_system_meta = any(res.get('is_system_meta', False) for res in results)
            is_unclassified = all(res.get('matched_category') == "미분류" for res in results if not res.get('is_system_meta'))
            
            row_data = row.to_dict()
            row_data['analysis_results'] = json.dumps(results, ensure_ascii=False)
            row_data['source_file'] = self.metadata["analyzed_file_name"]
            row_data['analysis_timestamp'] = self.metadata["analysis_timestamp"]
            row_data['is_system_meta'] = has_system_meta
            row_data['exclude_from_insight'] = has_system_meta # 시스템 문구면 인사이트 제외
            
            chunk_results.append(row_data)
        
        processed_chunk = pd.DataFrame(chunk_results)
        temp_file = os.path.join(TEMP_DIR, f"chunk_{chunk_idx:04d}.csv")
        processed_chunk.to_csv(temp_file, index=False, encoding='utf-8-sig')

    def consolidate_results(self) -> pd.DataFrame:
        logger.info("결과 통합 시작...")
        chunk_files = [os.path.join(TEMP_DIR, f) for f in os.listdir(TEMP_DIR) if f.startswith("chunk_") and f.endswith(".csv")]
        chunk_files.sort()
        if not chunk_files: return pd.DataFrame()
        
        final_df = pd.concat([pd.read_csv(f) for f in chunk_files], ignore_index=True)
        
        # 타입 보정
        if 'is_system_meta' in final_df.columns:
            final_df['is_system_meta'] = final_df['is_system_meta'].astype(bool)
        if 'exclude_from_insight' in final_df.columns:
            final_df['exclude_from_insight'] = final_df['exclude_from_insight'].astype(bool)

        try: 
            final_df.to_parquet(FINAL_OUTPUT_PATH, index=False)
            logger.info(f"Parquet 저장 완료: {FINAL_OUTPUT_PATH}")
        except Exception as e:
            logger.error(f"Parquet 저장 실패: {e}")
            
        csv_path = str(FINAL_OUTPUT_PATH).replace(".parquet", ".csv")
        final_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        return final_df

    def generate_summary_stats(self, df: pd.DataFrame):
        logger.info("통계치 생성 중...")
        total_sentences = 0
        unclassified_count = 0
        system_meta_count = 0
        
        sentiment_counts = {"positive": 0, "negative": 0, "mixed": 0, "neutral": 0}
        product_sentiment_counts = {"positive": 0, "negative": 0, "mixed": 0, "neutral": 0}
        cs_sentiment_counts = {"positive": 0, "negative": 0, "mixed": 0, "neutral": 0}
        category_counts = {}
        attribute_counts = {}

        for _, row in df.iterrows():
            try:
                results = json.loads(row['analysis_results']) if isinstance(row['analysis_results'], str) else row['analysis_results']
            except: results = []

            for res in results:
                total_sentences += 1
                if res.get('is_system_meta'):
                    system_meta_count += 1
                else:
                    sent = res.get('final_sentiment', 'neutral')
                    sentiment_counts[sent] = sentiment_counts.get(sent, 0) + 1
                    
                    p_sent = res.get('product_sentiment')
                    if p_sent: product_sentiment_counts[p_sent] = product_sentiment_counts.get(p_sent, 0) + 1
                    
                    c_sent = res.get('cs_sentiment')
                    if c_sent: cs_sentiment_counts[c_sent] = cs_sentiment_counts.get(c_sent, 0) + 1
                    
                    if res.get('matched_category') == "미분류":
                        unclassified_count += 1
                    
                    for cat in res.get('matched_categories', []):
                        category_counts[cat] = category_counts.get(cat, 0) + 1
                    for attr in res.get('matched_attributes', []):
                        attribute_counts[attr] = attribute_counts.get(attr, 0) + 1

        self.metadata["analyzed_sentence_count"] = total_sentences
        self.metadata["system_meta_count"] = system_meta_count
        self.metadata["unclassified_count"] = unclassified_count
        self.metadata["raw_unclassified_rate"] = round((unclassified_count / total_sentences * 100), 2) if total_sentences > 0 else 0
        
        eff_total = total_sentences - system_meta_count
        self.metadata["effective_unclassified_rate"] = round((unclassified_count / eff_total * 100), 2) if eff_total > 0 else 0
        self.metadata["excluded_sentence_count"] = self.metadata["total_split_sentences"] - total_sentences

        summary = self.metadata.copy()
        summary.update({
            "sentiment_counts": sentiment_counts,
            "product_sentiment_counts": product_sentiment_counts,
            "cs_sentiment_counts": cs_sentiment_counts,
            "category_counts": category_counts,
            "attribute_counts": attribute_counts
        })
        
        with open(SUMMARY_STATS_PATH, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=4, ensure_ascii=False)
        return summary
