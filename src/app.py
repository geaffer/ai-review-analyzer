import sys
import os
import json
import glob
from pathlib import Path
from datetime import datetime
import pandas as pd
import streamlit as st

# 프로젝트 루트 경로를 sys.path에 추가 (ModuleNotFoundError 방지)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 내부 모듈 임포트
from src.utils.data_io import load_review_file, infer_column_mapping
from src.pipeline.batch_processor import BatchProcessor

# 프로젝트 하위 경로 설정
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
SUMMARY_STATS_PATH = PROCESSED_DIR / "summary_stats.json"
FINAL_RESULTS_PARQUET = PROCESSED_DIR / "final_results.parquet"
FINAL_RESULTS_CSV = PROCESSED_DIR / "final_results.csv"
TEMP_DIR = DATA_DIR / "temp"

# 페이지 설정
st.set_page_config(
    page_title="AI 리뷰 분석 & 마케팅 인사이트",
    page_icon="✅",
    layout="wide"
)

# --- 데이터 처리 유틸리티 ---

@st.cache_data
def load_summary_stats():
    if os.path.exists(SUMMARY_STATS_PATH):
        try:
            with open(SUMMARY_STATS_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            st.error(f"통계 파일 읽기 오류: {e}")
    return None

@st.cache_data
def load_final_results():
    if os.path.exists(FINAL_RESULTS_PARQUET):
        try:
            return pd.read_parquet(FINAL_RESULTS_PARQUET)
        except:
            pass
    if os.path.exists(FINAL_RESULTS_CSV):
        try:
            return pd.read_csv(FINAL_RESULTS_CSV)
        except:
            pass
    return None

@st.cache_data
def get_flattened_df(df):
    """
    분석 결과 JSON이 포함된 DataFrame을 문장/속성 단위로 평탄화합니다.
    """
    rows = []
    if df is None or df.empty:
        return pd.DataFrame()

    for _, review_row in df.iterrows():
        try:
            analysis_results = review_row['analysis_results']
            if isinstance(analysis_results, str):
                analysis_list = json.loads(analysis_results)
            else:
                analysis_list = analysis_results

            if not analysis_list:
                rows.append({
                    "original_review": review_row.get('review_text', ''),
                    "sentence": review_row.get('review_text', ''),
                    "final_sentiment": "neutral",
                    "product_sentiment": "neutral",
                    "cs_sentiment": None,
                    "category": "미분류",
                    "attribute": "기타",
                    "keywords": [],
                    "rating": review_row.get('rating', 0),
                    "review_date": str(review_row.get('review_date', '')),
                    "is_cs": False
                })
                continue
                
            for res in analysis_list:
                # 컬럼명 유연성 확보
                cats = res.get('matched_categories') or res.get('category', [])
                if isinstance(cats, str): cats = [cats]
                
                attrs = res.get('matched_attributes') or res.get('attribute', [])
                if isinstance(attrs, str): attrs = [attrs]
                
                primary_cat = cats[0] if cats else "미분류"
                primary_attr = attrs[0] if attrs else "기타"

                rows.append({
                    "original_review": review_row.get('review_text', ''),
                    "sentence": res.get('original_sentence', ''),
                    "final_sentiment": res.get('final_sentiment', 'neutral'),
                    "product_sentiment": res.get('product_sentiment'),
                    "cs_sentiment": res.get('cs_sentiment'),
                    "category": primary_cat,
                    "attribute": primary_attr,
                    "keywords": res.get('matched_keywords') or res.get('keywords', []),
                    "rating": review_row.get('rating', 0),
                    "review_date": str(review_row.get('review_date', '')),
                    "is_cs": res.get('is_cs_issue', False)
                })
        except:
            continue
            
    return pd.DataFrame(rows)

def get_marketing_points(full_df):
    """
    긍정 리뷰 데이터를 기반으로 마케팅 소구점 테이블을 생성합니다.
    KeyError를 방지하기 위해 컬럼명을 동적으로 감지합니다.
    """
    if full_df is None or full_df.empty:
        return pd.DataFrame()

    # 실제 컬럼명 확인 및 매핑
    cols = full_df.columns.tolist()
    cat_col = 'category' if 'category' in cols else ('matched_categories' if 'matched_categories' in cols else None)
    attr_col = 'attribute' if 'attribute' in cols else ('matched_attributes' if 'matched_attributes' in cols else None)
    kw_col = 'keywords' if 'keywords' in cols else ('matched_keywords' if 'matched_keywords' in cols else None)
    sent_col = 'final_sentiment' if 'final_sentiment' in cols else None

    if not all([cat_col, attr_col, kw_col, sent_col]):
        return pd.DataFrame()

    # 긍정/복합 데이터 필터링
    pos_df = full_df[full_df[sent_col].isin(['positive', 'mixed'])]
    if pos_df.empty:
        return pd.DataFrame()

    # 카테고리+속성별 집계
    try:
        summary = pos_df.groupby([cat_col, attr_col]).agg({
            'sentence': 'count',
            kw_col: lambda x: list(set([str(item) for sublist in x for item in sublist if item]))[:3]
        }).reset_index()

        summary.columns = ['카테고리', '세부속성', '긍정 언급 수', '대표 키워드']
        
        # 전체 언급량 조인 (긍정 비율 계산용)
        total_counts = full_df.groupby([cat_col, attr_col]).size().reset_index(name='전체 언급 수')
        total_counts.columns = ['카테고리', '세부속성', '전체 언급 수']
        
        summary = summary.merge(total_counts, on=['카테고리', '세부속성'])
        summary['긍정 비율'] = (summary['긍정 언급 수'] / summary['전체 언급 수'] * 100).round(1)
        
        # 활용 방향 가이드
        guide_map = {
            "효능/효과": "광고 카피(기능성)", "사용감/제형": "상세페이지(텍스처)", 
            "보습/촉촉함": "상세페이지(수분력)", "향/색상": "SNS 컨텐츠", 
            "포장/편의": "편의성 강조", "가성비/가격": "프로모션", 
            "피부결/탄력/광": "개선효과 강조"
        }
        summary['활용 방향'] = summary['카테고리'].apply(lambda x: guide_map.get(x, "마케팅 활용"))
        
        return summary.sort_values('긍정 언급 수', ascending=False).head(15)
    except Exception as e:
        st.error(f"마케팅 소구점 생성 중 오류 발생: {e}")
        return pd.DataFrame()

# --- 메인 애플리케이션 ---

def main():
    st.title("📊 AI 리뷰 분석 결과 대시보드")
    
    # 1. 사이드바 - 파일 업로드 및 분석
    st.sidebar.header("📁 데이터 업로드 및 샘플 분석")
    uploaded_file = st.sidebar.file_uploader("리뷰 파일 업로드 (CSV, XLSX, XLS)", type=["csv", "xlsx", "xls"])
    
    if uploaded_file:
        st.sidebar.info("💡 새 파일이 감지되었습니다. 설정을 확인하세요.")
        df_uploaded = load_review_file(uploaded_file)
        
        if not df_uploaded.empty:
            cols = df_uploaded.columns.tolist()
            mapping_init = infer_column_mapping(df_uploaded)
            
            with st.sidebar.expander("⚙️ 컬럼 매핑 및 분석 설정", expanded=True):
                m_text = st.selectbox("리뷰 본문 컬럼", cols, index=cols.index(mapping_init['review_text']) if mapping_init['review_text'] in cols else 0)
                m_rating = st.selectbox("평점 컬럼", [None] + cols, index=cols.index(mapping_init['rating'])+1 if mapping_init['rating'] in cols else 0)
                m_date = st.selectbox("작성일 컬럼", [None] + cols, index=cols.index(mapping_init['review_date'])+1 if mapping_init['review_date'] in cols else 0)
                
                sample_size = st.selectbox("샘플 분석 크기", [100, 500, 1000], index=0)
                user_mapping = {"review_text": m_text, "rating": m_rating, "review_date": m_date}
                
                if st.button("🚀 샘플 분석 실행"):
                    # 기존 temp 초기화
                    if os.path.exists(TEMP_DIR):
                        for f in glob.glob(os.path.join(TEMP_DIR, "*")): 
                            try: os.remove(f)
                            except: pass
                    
                    with st.status("데이터 분석 진행 중...", expanded=True) as status:
                        st.write("모델 로딩 및 분석 시작...")
                        processor = BatchProcessor()
                        processor.process_input(df_uploaded, mapping=user_mapping, limit=sample_size)
                        st.write("결과 통합 및 통계 생성 중...")
                        final_df = processor.consolidate_results()
                        processor.generate_summary_stats(final_df)
                        status.update(label="분석 완료!", state="complete", expanded=False)
                    
                    st.sidebar.success("✅ 분석 데이터가 갱신되었습니다.")
                    st.cache_data.clear() # 캐시 초기화
                    st.rerun()

    # 2. 대시보드 필터 (사이드바 하단)
    st.sidebar.markdown("---")
    st.sidebar.header("🔍 대시보드 필터")
    
    # 데이터 먼저 로드하여 필터 옵션 구성
    raw_df = load_final_results()
    stats = load_summary_stats()

    if raw_df is not None and stats is not None:
        full_df = get_flattened_df(raw_df)
        
        selected_sentiment = st.sidebar.multiselect("최종 감성 선택", ["positive", "negative", "mixed", "neutral"], default=["positive", "negative", "mixed", "neutral"])
        
        all_cats = sorted(full_df['category'].unique().tolist()) if not full_df.empty else []
        selected_categories = st.sidebar.multiselect("카테고리 선택", all_cats, default=all_cats)
        
        only_pos = st.sidebar.checkbox("긍정 리뷰만 보기")
        only_neg = st.sidebar.checkbox("부정 리뷰만 보기")
        include_mixed = st.sidebar.checkbox("Mixed(복합) 포함", value=True)
        exclude_cs = st.sidebar.checkbox("CS 이슈 제외하고 보기")

        # 필터 적용
        if not full_df.empty:
            filtered_df = full_df[
                (full_df['final_sentiment'].isin(selected_sentiment)) &
                (full_df['category'].isin(selected_categories))
            ]
            if only_pos: filtered_df = filtered_df[filtered_df['final_sentiment'] == 'positive']
            if only_neg: filtered_df = filtered_df[filtered_df['final_sentiment'] == 'negative']
            if not include_mixed: filtered_df = filtered_df[filtered_df['final_sentiment'] != 'mixed']
            if exclude_cs: filtered_df = filtered_df[filtered_df['is_cs'] == False]
        else:
            filtered_df = full_df

        # --- 대시보드 본문 렌더링 ---

        # 1. 핵심 분석 지표
        st.subheader("📌 핵심 분석 지표")
        m1, m2, m3, m4, m5 = st.columns(5)
        total_rev = len(raw_df)
        total_sent = len(full_df)
        neg_mixed_count = len(full_df[full_df['final_sentiment'].isin(['negative', 'mixed'])]) if not full_df.empty else 0
        cs_issue_count = len(full_df[full_df['is_cs'] == True]) if not full_df.empty else 0
        
        m1.metric("전체 리뷰 수", f"{total_rev:,}건")
        m2.metric("분석 문장 수", f"{total_sent:,}개")
        m3.metric("부정/복합 비율", f"{round(neg_mixed_count/total_sent*100, 1) if total_sent > 0 else 0}%")
        m4.metric("CS 이슈 수", f"{cs_issue_count:,}건")
        m5.metric("CS 이슈 비율", f"{round(cs_issue_count/total_sent*100, 1) if total_sent > 0 else 0}%")
        st.markdown("---")

        # 2. 감성 분포 현황
        st.subheader("😊 감성 분포 현황")
        if not full_df.empty:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.write("**최종 통합 감성**")
                st.bar_chart(full_df['final_sentiment'].value_counts())
            with c2:
                st.write("**제품 품질 감성**")
                st.bar_chart(full_df['product_sentiment'].dropna().value_counts())
            with c3:
                st.write("**배송/CS 감성**")
                st.bar_chart(full_df['cs_sentiment'].dropna().value_counts())
        else:
            st.write("표시할 감성 데이터가 없습니다.")
        st.markdown("---")

        # 3. 🚨 부정 리뷰 핵심 원인
        st.header("🚨 부정 리뷰 핵심 원인")
        if not full_df.empty:
            neg_only_df = full_df[full_df['final_sentiment'].isin(['negative', 'mixed'])]
            
            dn1, dn2, dn3, dn4 = st.columns(4)
            dn1.info(f"**Negative 문장**: {len(full_df[full_df['final_sentiment']=='negative']):,}개")
            dn2.warning(f"**Mixed 문장**: {len(full_df[full_df['final_sentiment']=='mixed']):,}개")
            dn3.error(f"**제품 부정**: {len(full_df[full_df['product_sentiment']=='negative']):,}개")
            dn4.error(f"**CS 부정**: {len(full_df[full_df['cs_sentiment']=='negative']):,}개")

            # 4. 부정 카테고리/속성 분석
            st.markdown("#### 📊 부정 발생 지점 (Top 10)")
            cc1, cc2 = st.columns(2)
            cc1.write("**카테고리별 부정 언급량**")
            cc1.bar_chart(neg_only_df['category'].value_counts().head(10))
            cc2.write("**세부속성별 부정 언급량**")
            cc2.bar_chart(neg_only_df['attribute'].value_counts().head(10))

            st.write("**📈 부정 비율이 높은 카테고리 (최소 3건 이상)**")
            cat_t = full_df['category'].value_counts()
            cat_n = neg_only_df['category'].value_counts()
            n_ratio_df = pd.DataFrame({'total': cat_t, 'negative': cat_n}).fillna(0)
            n_ratio_df = n_ratio_df[n_ratio_df['total'] >= 3]
            n_ratio_df['ratio'] = (n_ratio_df['negative'] / n_ratio_df['total'] * 100).round(1)
            st.table(n_ratio_df.sort_values('ratio', ascending=False).head(10)[['total', 'negative', 'ratio']].rename(columns={'total': '전체 언급', 'negative': '부정 언급', 'ratio': '부정 비율(%)'}))

            # 5. 실제 부정 리뷰 문장
            st.markdown("#### 💬 실제 부정 리뷰 문장 (최신 20개)")
            st.dataframe(neg_only_df.sort_values('review_date', ascending=False).head(20)[['sentence', 'final_sentiment', 'product_sentiment', 'cs_sentiment', 'category', 'attribute', 'keywords', 'rating', 'review_date']], use_container_width=True)
        else:
            st.write("부정 데이터가 없습니다.")
        st.markdown("---")

        # 6. ✅ 긍정 리뷰 핵심 포인트
        st.header("✅ 긍정 리뷰 핵심 포인트")
        if not full_df.empty:
            pos_only_df = full_df[full_df['final_sentiment'].isin(['positive', 'mixed'])]
            
            dp1, dp2, dp3, dp4 = st.columns(4)
            dp1.info(f"**Positive 문장**: {len(full_df[full_df['final_sentiment']=='positive']):,}개")
            dp2.success(f"**긍정 비율**: {round(len(full_df[full_df['final_sentiment']=='positive'])/total_sent*100, 1) if total_sent > 0 else 0}%")
            dp3.success(f"**제품 긍정**: {len(full_df[full_df['product_sentiment']=='positive']):,}개")
            dp4.success(f"**CS 긍정**: {len(full_df[full_df['cs_sentiment']=='positive']):,}개")

            # 7. 긍정 카테고리/속성 분석
            st.markdown("#### 📊 긍정 발생 지점 (Top 10)")
            cp1, cp2 = st.columns(2)
            cp1.write("**카테고리별 긍정 언급량**")
            cp1.bar_chart(pos_only_df['category'].value_counts().head(10))
            cp2.write("**세부속성별 긍정 언급량**")
            cp2.bar_chart(pos_only_df['attribute'].value_counts().head(10))

            st.write("**📈 긍정 만족도가 높은 카테고리 (최소 3건 이상)**")
            cat_p = pos_only_df['category'].value_counts()
            p_ratio_df = pd.DataFrame({'total': cat_t, 'positive': cat_p}).fillna(0)
            p_ratio_df = p_ratio_df[p_ratio_df['total'] >= 3]
            p_ratio_df['ratio'] = (p_ratio_df['positive'] / p_ratio_df['total'] * 100).round(1)
            st.table(p_ratio_df.sort_values('ratio', ascending=False).head(10)[['total', 'positive', 'ratio']].rename(columns={'total': '전체 언급', 'positive': '긍정 언급', 'ratio': '긍정 비율(%)'}))

            # 8. 실제 긍정 리뷰 문장
            st.markdown("#### 💬 실제 긍정 리뷰 문장 (최신 20개)")
            st.dataframe(pos_only_df.sort_values('review_date', ascending=False).head(20)[['sentence', 'final_sentiment', 'category', 'attribute', 'rating', 'review_date']], use_container_width=True)
        else:
            st.write("긍정 데이터가 없습니다.")
        st.markdown("---")

        # 9. 🎯 광고/상세페이지 소구점 후보
        st.header("🎯 광고/상세페이지 소구점 후보")
        mkt_df = get_marketing_points(full_df)
        if mkt_df is not None and not mkt_df.empty:
            st.table(mkt_df[['카테고리', '세부속성', '긍정 언급 수', '긍정 비율', '대표 키워드', '활용 방향']].rename(columns={'긍정 비율': '긍정 비율(%)'}))
        else:
            st.write("소구점 후보를 생성할 데이터가 부족합니다.")
        st.markdown("---")

        # 10. 전체 분석 결과 미리보기
        st.header("📋 전체 분석 데이터 조회")
        st.write(f"현재 필터링된 데이터: {len(filtered_df):,}행")
        st.dataframe(filtered_df.head(500), use_container_width=True)
        
        # 다운로드 버튼
        csv_data = filtered_df.to_csv(index=False, encoding='utf-8-sig')
        st.download_button(label="📊 필터링된 결과 CSV 다운로드", data=csv_data, file_name=f"analysis_result_{datetime.now().strftime('%Y%m%d')}.csv", mime="text/csv")
        
    else:
        st.warning("🚨 분석 데이터가 없습니다. 왼쪽 사이드바에서 파일을 업로드하고 '샘플 분석 실행'을 눌러주세요.")

if __name__ == "__main__":
    main()
