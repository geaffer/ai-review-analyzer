# AI Review Analyzer (Beauty MVP)

뷰티 제품 리뷰를 문장 단위로 분석하여 제품 개선 인사이트와 마케팅 소구점을 도출하는 오픈소스 기반 분석 툴입니다.

## 🚀 주요 기능
- **계층형 분석**: 30개 이상의 뷰티 특화 세부 속성 자동 분류.
- **앙상블 감성 분석**: HF 모델과 규칙 기반 사전을 결합한 정교한 감성 판정.
- **우선순위 매칭**: 범용 감성(좋아요 등)보다 구체적인 제품 효능을 우선적으로 분류.
- **마케팅 인사이트**: 긍정 리뷰 패턴을 분석하여 광고 및 상세페이지 소구점 제안.
- **대용량 대응**: 배치 단위 처리 파이프라인 및 고속 Parquet 로딩.

## 🛠️ 설치 및 로컬 실행 방법

### 1. 환경 설정 및 필수 라이브러리 설치
```bash
# 프로젝트 폴더 이동
cd ai-review-analyzer

# 필요 라이브러리 설치
pip install -r requirements.txt
```

### 2. 대시보드 실행
```bash
streamlit run src/app.py
```

---

## ☁️ Streamlit Community Cloud 배포 방법

본 프로젝트는 GitHub과 연동하여 **Streamlit Community Cloud**에 무료로 배포할 수 있습니다.

### 1. GitHub 준비
- 본 리포지토리를 GitHub에 Push합니다.
- `.gitignore` 설정에 따라 대용량 원본 데이터와 개인 설정 파일은 제외됩니다.

### 2. Streamlit Cloud 설정
1. [Streamlit Community Cloud](https://share.streamlit.io/)에 접속하여 로그인합니다.
2. **"New app"** 또는 **"Create app"** 버튼을 클릭합니다.
3. **Repository**에서 본인의 리포지토리를 선택합니다.
4. **Branch**를 `main`으로 설정합니다.
5. **Main file path**를 `src/app.py`로 입력합니다.
6. **"Deploy!"** 버튼을 클릭합니다.

### 3. 클라우드 환경에서 사용법 (발표 시연용)
- 배포된 앱의 사이드바에 있는 **"파일 업로드"** 기능을 활용합니다.
- 분석하고자 하는 리뷰 파일(Excel/CSV)을 업로드합니다.
- 컬럼 매핑을 확인한 후 **"샘플 분석 실행"** (100/500/1000건) 버튼을 누릅니다.
- 분석이 완료되면 즉시 고도화된 인사이트 대시보드가 생성됩니다.

---

## 📂 프로젝트 구조
- `src/analyzer/`: 4단계 우선순위 매칭 및 감성 분석 엔진.
- `src/pipeline/`: 대용량 처리를 위한 배치 프로세서.
- `data/`: 도메인 사전(`review_lexicon.csv`) 및 시연용 샘플 데이터.
- `config/`: 시스템 설정값 관리.
