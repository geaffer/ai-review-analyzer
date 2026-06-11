# 4. Architecture (아키텍처 설계)

## 시스템 구조
본 프로젝트는 **데이터 수집 -> 배치 분석 -> 데이터 저장 -> 시각화**의 4단계 파이프라인으로 구성됩니다.

```mermaid
graph LR
    A[Raw Data: CSV/XLSX] --> B[Batch Processor]
    B --> C{Ensemble Engine}
    C -->|Hugging Face| D[Sentiment Model]
    C -->|Lexicon| E[Beauty Dictionary]
    D & E --> F[Processed Data: Parquet]
    F --> G[Streamlit Dashboard]
    G --> H[User Insights]
```

## 기술 스택
- **Language**: Python 3.10+
- **Analysis**: Hugging Face 공개 한국어 감성분석 모델(matthewburke/korean_sentiment) 활용, Pandas
- **Storage**: Apache Parquet (대용량 읽기 최적화), JSON (통계용)
- **Visualization**: Streamlit
- **Deployment**: Streamlit Cloud

## 주요 설계 결정
1. **Parquet 포맷 채택**: CSV 대비 읽기 속도가 수십 배 빠르며, 메모리 점유율이 낮아 대용량 처리에 적합함.
2. **Chunking 전략**: 메모리 부족 방지를 위해 데이터를 일정 단위로 끊어서 분석하고 중간 저장함.
3. **앙상블 로직**: 모델이 놓치기 쉬운 도메인 용어(예: "떡짐", "광채")를 사전 기반 필터로 보완함.
