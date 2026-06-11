# 12. Project Context (프로젝트 컨텍스트)

## 프로젝트 개요
- **이름**: AI 기반 뷰티 리뷰 감성 분석 대시보드
- **상태**: 구현 및 배포 완료 (v1.0)
- **목적**: 뷰티 리뷰 데이터에서 실질적인 인사이트를 도출하는 오픈소스 기반 AI 파이프라인 구축.

## 환경 설정 및 실행 방법
1. **의존성 설치**:
   ```bash
   pip install -r requirements.txt
   ```
2. **대시보드 실행**:
   ```bash
   streamlit run src/app.py
   ```
3. **대량 브랜드 통합 분석 실행**:
   ```bash
   python src/pipeline/dongkook_aggregator.py --run --low-resource --resume
   ```

## 주요 파일 구조
- `src/app.py`: Streamlit 대시보드 메인.
- `src/analyzer/ensemble.py`: 감성 분석 및 사전 매칭 통합 로직.
- `src/analyzer/hf_sentiment.py`: 오픈소스 Hugging Face 감성분석 모델 로더.
- `src/analyzer/lexicon_matcher.py`: 뷰티 도메인 키워드 사전 매칭 엔진.
- `src/pipeline/batch_processor.py`: Chunk 단위 데이터 처리 파이프라인.
- `src/pipeline/dongkook_aggregator.py`: 동국제약 등 브랜드 통합 분석기.
- `src/utils/data_io.py`: CSV/XLSX/Parquet 입출력 유틸리티.
- `src/utils/lexicon_loader.py`: 분석 사전 로딩 유틸리티.

## 배포 정보
- **플랫폼**: Streamlit Community Cloud
- **URL**: [사용자 배포 URL 기입]
