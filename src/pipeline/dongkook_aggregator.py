import os
import re
import sys
import json
import time
import glob
import pandas as pd
from pathlib import Path
from datetime import datetime
from collections import Counter
import argparse

# 프로젝트 루트 설정
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.data_io import load_review_file, infer_column_mapping, normalize_review_dataframe
from src.analyzer.ensemble import EnsembleAnalyzer
from config.settings import TEMP_DIR, PROCESSED_DIR, SUMMARY_STATS_PATH, FINAL_OUTPUT_PATH, CHUNK_SIZE

class DongkookAggregator:
    def __init__(self, brand_name="동국제약"):
        self.brand_name = brand_name
        self.analyzer = EnsembleAnalyzer()
        self.raw_dir = PROJECT_ROOT / "data" / "raw"
        self.temp_dongkook_dir = PROJECT_ROOT / "data" / "temp" / "dongkook"
        self.processed_dir = PROJECT_ROOT / "data" / "processed"
        
        # 폴더 생성
        for d in [self.temp_dongkook_dir, self.processed_dir]:
            if not os.path.exists(d): os.makedirs(d)

        # 메타데이터 초기화
        self.analysis_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.metadata = {
            "analyzed_file_list": [],
            "analysis_timestamp": self.analysis_time,
            "original_row_count_total": 0,
            "analyzed_row_count_total": 0,
            "total_split_sentences": 0,
            "system_meta_count": 0,
            "analyzed_sentence_count": 0
        }

    def find_target_files(self):
        """동국제약 키워드가 포함된 모든 엑셀/CSV 파일을 찾습니다."""
        files = glob.glob(str(self.raw_dir / "*동국제약*.*"))
        valid_files = [f for f in files if f.lower().endswith(('.xlsx', '.xls', '.csv'))]
        valid_files.sort()
        return valid_files

    def extract_channel(self, file_name):
        """파일명에서 괄호 안의 채널명을 추출합니다."""
        match = re.search(r'\((.*?)\)', file_name)
        return match.group(1) if match else "기타"

    def dry_run(self):
        """분석 전 데이터 규모와 매핑 상태를 점검합니다."""
        print("="*60)
        print(f"   [Dry-Run] {self.brand_name} 브랜드 통합 분석 점검")
        print("="*60)
        
        target_files = self.find_target_files()
        if not target_files:
            print("분석 대상 파일을 찾을 수 없습니다.")
            return False

        total_rows = 0
        file_info = []

        for i, f_path in enumerate(target_files):
            f_name = os.path.basename(f_path)
            channel = self.extract_channel(f_name)
            
            try:
                # 헤더만 읽어서 정보 추출
                df = load_review_file(f_path)
                rows = len(df)
                mapping = infer_column_mapping(df)
                total_rows += rows
                
                info = {
                    "index": i + 1,
                    "file_name": f_name,
                    "channel": channel,
                    "rows": rows,
                    "mapping": mapping,
                    "status": "Ready" if mapping.get('review_text') else "No Text Column"
                }
                file_info.append(info)
                print(f"[{i+1}/{len(target_files)}] {f_name:<40} | {rows:>7,}건 | {info['status']}")
            except Exception as e:
                print(f"[{i+1}/{len(target_files)}] {f_name:<40} | Error: {str(e)}")

        print("-" * 60)
        print(f"총 대상 파일: {len(file_info)}개")
        print(f"총 예상 리뷰: {total_rows:,}건")
        
        # 처리 속도 추정 (현재 동국제약 1,323건 50초 기준 -> 약 0.038초/건)
        est_seconds = total_rows * 0.038
        est_minutes = est_seconds / 60
        print(f"예상 소요 시간: 약 {est_minutes:.1f}분 (Batch Inference 적용 기준)")
        print("="*60)
        return True

    def run_analysis(self, low_resource=False, resume=False, limit=None):
        """실제 대규모 분석을 실행합니다."""
        target_files = self.find_target_files()
        if not target_files: return

        # 1. 초기화 (resume 모드가 아닐 때만)
        if not resume:
            print("\n[1/4] 기존 분석 데이터 초기화 중...")
            for f in glob.glob(str(self.temp_dongkook_dir / "*.parquet")):
                try: os.remove(f)
                except: pass

        overall_start_time = time.time()
        
        # 설정 조정 (Low Resource 모드)
        active_chunk_size = 50 if low_resource else 200
        active_batch_size = 8 if low_resource else 32
        
        processing_stats = []
        total_rows_processed = 0
        total_sentences_processed = 0
        
        # 2. 파일별 순회 분석
        print(f"[2/4] 브랜드 통합 분석 시작 (총 {len(target_files)}개 파일)...")
        print(f"설정: LowResource={low_resource}, Resume={resume}, Limit={limit}")
        
        for f_idx, f_path in enumerate(target_files):
            f_name = os.path.basename(f_path)
            channel = self.extract_channel(f_name)
            
            if limit and total_rows_processed >= limit:
                print(f"\nLimit {limit}건 도달. 분석을 중단합니다.")
                break

            print(f"\n[{f_idx+1}/{len(target_files)}] {f_name} 처리 중...")
            
            file_start_time = time.time()
            try:
                df_raw = load_review_file(f_path)
                mapping = infer_column_mapping(df_raw)
                normalized_df = normalize_review_dataframe(df_raw, mapping)
                
                if normalized_df.empty:
                    print(f"   - 처리 건너뜀: 유효한 데이터 없음")
                    continue

                # Chunk 처리
                num_chunks = (len(normalized_df) // active_chunk_size) + 1
                for c_idx in range(num_chunks):
                    if limit and total_rows_processed >= limit:
                        break

                    start_i = c_idx * active_chunk_size
                    end_i = min((c_idx + 1) * active_chunk_size, len(normalized_df))
                    if start_i >= end_i: break
                    
                    chunk_file_name = f"file_{f_idx:03d}_chunk_{c_idx:04d}.parquet"
                    temp_chunk_path = self.temp_dongkook_dir / chunk_file_name

                    # Resume 모드: 파일이 이미 있으면 건너뜀
                    if resume and os.path.exists(temp_chunk_path):
                        rows_in_chunk = end_i - start_i
                        total_rows_processed += rows_in_chunk
                        print(f"   - Chunk {c_idx+1}/{num_chunks} 건너뜀 (이미 존재)")
                        continue

                    chunk = normalized_df.iloc[start_i:end_i].copy()
                    
                    # 앙상블 분석 (Batch 모드 사용)
                    chunk_results = []
                    for _, row in chunk.iterrows():
                        # 문장 분리 및 분석
                        results = self.analyzer.analyze_review(str(row['review_text']))
                        
                        for res in results:
                            flat_res = {
                                "source_file": f_name,
                                "channel_name": channel,
                                "analysis_timestamp": self.analysis_time,
                                "original_row_index": start_i + _,
                                "review_text": row['review_text'],
                                "rating": row.get('rating', 0),
                                "review_date": row.get('review_date', ''),
                                "sentence": res.get('original_sentence'),
                                "final_sentiment": res.get('final_sentiment'),
                                "product_sentiment": res.get('product_sentiment'),
                                "cs_sentiment": res.get('cs_sentiment'),
                                "category": res.get('matched_categories')[0] if res.get('matched_categories') else "미분류",
                                "attribute": res.get('matched_attributes')[0] if res.get('matched_attributes') else "기타",
                                "matched_keywords": ",".join(res.get('matched_keywords', [])),
                                "is_system_meta": res.get('is_system_meta', False),
                                "exclude_from_insight": res.get('is_system_meta', False)
                            }
                            chunk_results.append(flat_res)
                            total_sentences_processed += 1
                    
                    # 중간 결과 저장 (Parquet)
                    temp_chunk_df = pd.DataFrame(chunk_results)
                    temp_chunk_df.to_parquet(temp_chunk_path, index=False)
                    
                    total_rows_processed += len(chunk)
                    
                    if (c_idx + 1) % 5 == 0:
                        print(f"   - Chunk {c_idx+1}/{num_chunks} 완료...")
                    
                    if low_resource:
                        time.sleep(0.5) # 부하 감소를 위한 짧은 휴식

                file_duration = time.time() - file_start_time
                print(f"   - 파일 처리 완료: {f_name}, 소요시간 {file_duration:.1f}초")
                
                processing_stats.append({
                    "source_file": f_name,
                    "channel_name": channel,
                    "total_rows": len(df_raw),
                    "status": "Success"
                })

            except Exception as e:
                print(f"   - [실패] {f_name}: {str(e)}")
                processing_stats.append({
                    "source_file": f_name,
                    "channel_name": channel,
                    "status": "Fail",
                    "error_message": str(e)
                })

        # 3. 결과 통합
        print("\n[3/4] 전체 데이터 통합 중...")
        all_temp_files = glob.glob(str(self.temp_dongkook_dir / "*.parquet"))
        if not all_temp_files:
            print("통합할 데이터가 없습니다.")
            return

        final_df = pd.concat([pd.read_parquet(fp) for fp in all_temp_files], ignore_index=True)
        
        # 최종 결과 저장
        DONGKOOK_PARQUET = self.processed_dir / "dongkook_final_results.parquet"
        DONGKOOK_CSV = self.processed_dir / "dongkook_final_results.csv"
        
        final_df.to_parquet(DONGKOOK_PARQUET, index=False)
        final_df.to_csv(DONGKOOK_CSV, index=False, encoding='utf-8-sig')
        
        # 시스템 기본 파일 갱신 (대시보드용)
        final_df.to_parquet(FINAL_OUTPUT_PATH, index=False)
        final_df.to_csv(str(FINAL_OUTPUT_PATH).replace(".parquet", ".csv"), index=False, encoding='utf-8-sig')

        # 4. 요약 통계 생성
        print("[4/4] 통계 리포트 생성 중...")
        overall_duration = time.time() - overall_start_time
        
        # 통계 계산
        sent_counts = final_df['final_sentiment'].value_counts().to_dict()
        cat_counts = final_df[final_df['is_system_meta']==False]['category'].value_counts().head(10).to_dict()
        attr_counts = final_df[final_df['is_system_meta']==False]['attribute'].value_counts().head(10).to_dict()
        
        # 채널별 요약
        channel_summary = final_df.groupby('channel_name').agg({
            'source_file': 'nunique',
            'sentence': 'count'
        }).rename(columns={'source_file': 'file_count', 'sentence': 'analyzed_sentence_count'}).to_dict(orient='index')

        summary_stats = {
            "analysis_type": "brand_aggregate",
            "brand_name": "동국제약",
            "analyzed_file_list": [os.path.basename(f) for f in target_files],
            "file_count": len(target_files),
            "original_row_count_total": int(sum(s.get('total_rows', 0) for s in processing_stats if s.get('total_rows'))),
            "analyzed_row_count_total": total_rows_processed,
            "analyzed_sentence_count": total_sentences_processed,
            "total_processing_time_seconds": round(overall_duration, 2),
            "average_reviews_per_second": round(total_rows_processed / overall_duration, 2) if overall_duration > 0 else 0,
            "final_sentiment_distribution": sent_counts,
            "category_top10": cat_counts,
            "attribute_top10": attr_counts,
            "channel_summary": channel_summary,
            "file_summary": processing_stats
        }

        with open(self.processed_dir / "dongkook_summary_stats.json", "w", encoding="utf-8") as f:
            json.dump(summary_stats, f, indent=4, ensure_ascii=False)
        
        # 별도 처리 리포트 저장
        with open(self.processed_dir / "dongkook_file_processing_report.json", "w", encoding="utf-8") as f:
            json.dump(processing_stats, f, indent=4, ensure_ascii=False)
        
        # 시스템 기본 통계 갱신 (대시보드용)
        with open(SUMMARY_STATS_PATH, "w", encoding="utf-8") as f:
            json.dump(summary_stats, f, indent=4, ensure_ascii=False)

        print(f"\n✅ 브랜드 통합 분석 완료! (총 {total_rows_processed:,}건, {overall_duration:.1f}초)")
        print(f"최종 결과 저장: {DONGKOOK_PARQUET}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="동국제약 브랜드 통합 분석 도구")
    parser.add_argument("--run", action="store_true", help="분석 실행")
    parser.add_argument("--dry-run", action="store_true", help="분석 전 데이터 점검 (기본)")
    parser.add_argument("--low-resource", action="store_true", help="시스템 부하 감소 모드")
    parser.add_argument("--resume", action="store_true", help="중단된 부분부터 재개")
    parser.add_argument("--limit", type=int, help="분석할 최대 리뷰 수 제한")
    
    args = parser.parse_args()
    aggregator = DongkookAggregator()
    
    if args.run:
        aggregator.run_analysis(low_resource=args.low_resource, resume=args.resume, limit=args.limit)
    else:
        aggregator.dry_run()
        print("\n실제 분석을 실행하려면 아래 명령어를 입력하세요:")
        print("python src/pipeline/dongkook_aggregator.py --run")
        print("python src/pipeline/dongkook_aggregator.py --run --low-resource --resume")
