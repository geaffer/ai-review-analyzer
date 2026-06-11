# 5. Epics (에픽 분해)

## Epic 1: 데이터 처리 파이프라인 구축
- 대용량 CSV/Excel 파일을 중단 없이 읽고 쓰기 위한 기반 마련.
- Chunk 단위 처리 및 중간 결과 보존 로직 구현.

## Epic 2: 고성능 감성 분석 엔진 개발
- Hugging Face 오픈소스 모델 선정 및 로컬 로딩 구현.
- 뷰티 도메인 특화 사전(Lexicon) 구축 및 앙상블 로직 적용.

## Epic 3: 인터랙티브 대시보드 개발
- Streamlit을 활용한 데이터 시각화 인터페이스 구축.
- 필터링, 검색, 요약 리포트 생성 기능 포함.

## Epic 4: 성능 최적화 및 배포
- Batch Inference 및 Multiprocessing을 통한 분석 속도 향상.
- Streamlit Cloud 배포 및 타 환경 호환성 검증.
