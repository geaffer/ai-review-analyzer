import sys
import os
import json
import glob
import copy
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
from src.analyzer.unsupervised import cluster_after_classification, cluster_before_classification
from src.utils.lexicon_loader import load_lexicon

def dict_to_csv_data(lex_dict):
    rows = []
    for cat, attrs in lex_dict.items():
        for attr, data in attrs.items():
            rows.append({
                "대분류": cat,
                "세부속성": attr,
                "주요키워드": ",".join(data.get("keywords", [])),
                "긍정표현": ",".join(data.get("positive_patterns", [])),
                "부정표현": ",".join(data.get("negative_patterns", [])),
                "해석포인트": data.get("insight_point", "")
            })
    return pd.DataFrame(rows).to_csv(index=False, encoding="utf-8-sig")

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
    if full_df is None or full_df.empty:
        return pd.DataFrame()

    cols = full_df.columns.tolist()
    cat_col = 'category' if 'category' in cols else ('matched_categories' if 'matched_categories' in cols else None)
    attr_col = 'attribute' if 'attribute' in cols else ('matched_attributes' if 'matched_attributes' in cols else None)
    kw_col = 'keywords' if 'keywords' in cols else ('matched_keywords' if 'matched_keywords' in cols else None)
    sent_col = 'final_sentiment' if 'final_sentiment' in cols else None

    if not all([cat_col, attr_col, kw_col, sent_col]):
        return pd.DataFrame()

    pos_df = full_df[full_df[sent_col].isin(['positive', 'mixed'])]
    if pos_df.empty:
        return pd.DataFrame()

    try:
        summary = pos_df.groupby([cat_col, attr_col]).agg({
            'sentence': 'count',
            kw_col: lambda x: list(set([str(item) for sublist in x for item in sublist if item]))[:3]
        }).reset_index()

        summary.columns = ['카테고리', '세부속성', '긍정 언급 수', '대표 키워드']
        total_counts = full_df.groupby([cat_col, attr_col]).size().reset_index(name='전체 언급 수')
        total_counts.columns = ['카테고리', '세부속성', '전체 언급 수']
        summary = summary.merge(total_counts, on=['카테고리', '세부속성'])
        summary['긍정 비율'] = (summary['긍정 언급 수'] / summary['전체 언급 수'] * 100).round(1)
        
        guide_map = {
            "효능/효과": "광고 카피(기능성)", "사용감/제형": "상세페이지(텍스처)", 
            "보습/촉촉함": "상세페이지(수분력)", "향/색상": "SNS 컨텐츠", 
            "포장/편의": "편의성 강조", "가성비/가격": "프로모션", 
            "피부결/탄력/광": "개선효과 강조"
        }
        summary['활용 방향'] = summary['카테고리'].apply(lambda x: guide_map.get(x, "마케팅 활용"))
        return summary.sort_values('긍정 언급 수', ascending=False).head(15)
    except:
        return pd.DataFrame()

# --- 메인 애플리케이션 ---

def main():
    st.title("📊 AI 리뷰 분석 결과 대시보드")
    
    # 1. 사이드바
    st.sidebar.header("📁 데이터 업로드 및 샘플 분석")
    uploaded_file = st.sidebar.file_uploader("리뷰 파일 업로드", type=["csv", "xlsx", "xls"])
    
    if uploaded_file:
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
                    if os.path.exists(TEMP_DIR):
                        for f in glob.glob(os.path.join(TEMP_DIR, "*")): 
                            try: os.remove(f)
                            except: pass
                    with st.status("데이터 분석 진행 중...") as status:
                        processor = BatchProcessor()
                        processor.process_input(df_uploaded, mapping=user_mapping, limit=sample_size)
                        final_df = processor.consolidate_results()
                        processor.generate_summary_stats(final_df)
                        status.update(label="분석 완료!", state="complete")
                    st.cache_data.clear()
                    # 분석 결과가 새로 생성되었으므로 비지도학습 결과 초기화
                    if 'clustering_res_df' in st.session_state: del st.session_state['clustering_res_df']
                    if 'lexicon_cand_df' in st.session_state: del st.session_state['lexicon_cand_df']
                    st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.header("🔍 대시보드 필터")
    
    raw_df = load_final_results()
    stats = load_summary_stats()

    if raw_df is not None and stats is not None:
        full_df = get_flattened_df(raw_df)
        selected_sentiment = st.sidebar.multiselect("최종 감성 선택", ["positive", "negative", "mixed", "neutral"], default=["positive", "negative", "mixed", "neutral"])
        all_cats = sorted(full_df['category'].unique().tolist()) if not full_df.empty else []
        selected_categories = st.sidebar.multiselect("카테고리 선택", all_cats, default=all_cats)
        
        filtered_df = full_df[
            (full_df['final_sentiment'].isin(selected_sentiment)) &
            (full_df['category'].isin(selected_categories))
        ] if not full_df.empty else full_df

        # --- 탭 구성 ---
        if 'old_stats' in st.session_state and 'new_stats' in st.session_state:
            tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["📌 요약", "🚨 부정/긍정 분석", "🎯 마케팅 소구점", "🔍 비지도학습 VOC 탐색", "📋 전체 데이터", "📈 개선 전/후 비교"])
        else:
            tab1, tab2, tab3, tab4, tab5 = st.tabs(["📌 요약", "🚨 부정/긍정 분석", "🎯 마케팅 소구점", "🔍 비지도학습 VOC 탐색", "📋 전체 데이터"])
            tab6 = None

        with tab1:
            st.subheader("📌 핵심 분석 지표")
            m1, m2, m3, m4, m5 = st.columns(5)
            total_rev = len(raw_df)
            total_sent = len(full_df)
            neg_mixed = len(full_df[full_df['final_sentiment'].isin(['negative', 'mixed'])]) if not full_df.empty else 0
            cs_issue = len(full_df[full_df['is_cs'] == True]) if not full_df.empty else 0
            
            m1.metric("전체 리뷰 수", f"{total_rev:,}건")
            m2.metric("분석 문장 수", f"{total_sent:,}개")
            m3.metric("부정/복합 비율", f"{round(neg_mixed/total_sent*100, 1) if total_sent > 0 else 0}%")
            m4.metric("CS 이슈 수", f"{cs_issue:,}건")
            m5.metric("CS 이슈 비율", f"{round(cs_issue/total_sent*100, 1) if total_sent > 0 else 0}%")
            
            st.subheader("😊 감성 분포 현황")
            if not full_df.empty:
                c1, c2, c3 = st.columns(3)
                c1.write("**최종 통합 감성**")
                c1.bar_chart(full_df['final_sentiment'].value_counts())
                c2.write("**제품 품질 감성**")
                c2.bar_chart(full_df['product_sentiment'].dropna().value_counts())
                c3.write("**배송/CS 감성**")
                c3.bar_chart(full_df['cs_sentiment'].dropna().value_counts())

        with tab2:
            st.header("🚨 부정 리뷰 핵심 원인")
            if not full_df.empty:
                neg_only = full_df[full_df['final_sentiment'].isin(['negative', 'mixed'])]
                cc1, cc2 = st.columns(2)
                cc1.write("**카테고리별 부정 언급량**")
                cc1.bar_chart(neg_only['category'].value_counts().head(10))
                cc2.write("**세부속성별 부정 언급량**")
                cc2.bar_chart(neg_only['attribute'].value_counts().head(10))
                st.markdown("#### 💬 실제 부정 리뷰 문장 (최신 20개)")
                st.dataframe(neg_only.sort_values('review_date', ascending=False).head(20)[['sentence', 'final_sentiment', 'category', 'attribute', 'review_date']], use_container_width=True)
            
            st.header("✅ 긍정 리뷰 핵심 포인트")
            if not full_df.empty:
                pos_only = full_df[full_df['final_sentiment'].isin(['positive', 'mixed'])]
                cp1, cp2 = st.columns(2)
                cp1.write("**카테고리별 긍정 언급량**")
                cp1.bar_chart(pos_only['category'].value_counts().head(10))
                cp2.write("**세부속성별 긍정 언급량**")
                cp2.bar_chart(pos_only['attribute'].value_counts().head(10))
                st.markdown("#### 💬 실제 긍정 리뷰 문장 (최신 20개)")
                st.dataframe(pos_only.sort_values('review_date', ascending=False).head(20)[['sentence', 'final_sentiment', 'category', 'attribute', 'review_date']], use_container_width=True)

        with tab3:
            st.header("🎯 광고/상세페이지 소구점 후보")
            mkt_df = get_marketing_points(full_df)
            if not mkt_df.empty:
                st.table(mkt_df[['카테고리', '세부속성', '긍정 언급 수', '긍정 비율', '대표 키워드', '활용 방향']])
            else:
                st.write("데이터가 부족합니다.")

        with tab4:
            st.header("🔍 비지도학습 VOC 탐색")
            st.markdown("기존 사전 분류 방식에서 놓칠 수 있는 **새로운 키워드와 소비자 패턴**을 머신러닝(K-Means)으로 찾아냅니다.")
            
            cluster_mode = st.radio("분석 모드 선택", ["사전 분류 후 클러스터링 (미분류/기타 집중)", "전체 리뷰 클러스터링 후 사전 매칭"])
            n_clusters = st.slider("클러스터 개수", 3, 8, 5)
            
            if st.button("🚀 비지도학습 분석 실행"):
                with st.spinner("머신러닝 클러스터링 및 스마트 후보 추출 중..."):
                    lexicon = load_lexicon()
                    if cluster_mode == "사전 분류 후 클러스터링 (미분류/기타 집중)":
                        target_data = full_df.rename(columns={'sentence': 'review_content', 'category': 'sentiment_attribute'})
                        res_df, cand_df, error = cluster_after_classification(target_data, lexicon, target_filter=['미분류', '기타'], n_clusters=n_clusters)
                    else:
                        target_data = raw_df.rename(columns={'review_text': 'review_content'})
                        res_df, cand_df, error = cluster_before_classification(target_data, lexicon, n_clusters=n_clusters)
                    
                    if error:
                        st.error(error)
                    elif res_df is not None:
                        st.session_state['clustering_res_df'] = res_df
                        st.session_state['lexicon_cand_df'] = cand_df
                        if 'selected_lexicon_candidates' in st.session_state: del st.session_state['selected_lexicon_candidates']
                        st.success(f"분석 완료! 총 {n_clusters}개의 클러스터를 발견했습니다.")

            if 'clustering_res_df' in st.session_state:
                res_df = st.session_state['clustering_res_df']
                cand_df = st.session_state['lexicon_cand_df']

                st.subheader("📦 클러스터링 결과")
                for _, row in res_df.iterrows():
                    with st.expander(f"클러스터 #{row['cluster_id']} ({row['review_count']}건) - {row['top_keywords']}"):
                        c1, c2 = st.columns([1, 2])
                        with c1:
                            st.write(f"**매칭 카테고리:** {row['matched_category']}")
                            if row['is_new_voc_candidate']: st.warning("⚠️ 신규 VOC 후보 군집")
                        with c2:
                            st.write("**대표 리뷰:**")
                            for r in row['representative_reviews']: st.write(f"- {r}")

                if cand_df is not None and not cand_df.empty:
                    st.markdown("---")
                    st.subheader("💡 문맥 기반 사전 보강 후보 (Top 30)")
                    st.markdown("단독 단어가 아닌 리뷰 **문맥 표현(Phrase)**을 중심으로 추출한 신규 VOC 후보입니다.")
                    
                    col_opt1, col_opt2 = st.columns(2)
                    with col_opt1: show_new_only = st.checkbox("기존 사전에 없는 표현만 보기", value=True)
                    with col_opt2: show_single_word = st.checkbox("단독 키워드 후보도 보기", value=False)
                    
                    display_df = cand_df.copy()
                    if show_new_only: display_df = display_df[display_df['is_already_in_lexicon'] == "No"]
                    if not show_single_word: display_df = display_df[display_df['candidate_phrase'] != "-"]
                    
                    if display_df.empty:
                        st.info("필터링 조건에 맞는 후보가 없습니다.")
                    else:
                        display_df = display_df.head(30).copy()
                        if "선택" not in display_df.columns: display_df.insert(0, "선택", False)
                        
                        with st.form("lexicon_candidate_form"):
                            st.markdown("사전에 반영할 후보를 체크한 뒤 **'선택 후보 확정'** 버튼을 눌러주세요.")
                            edited_df = st.data_editor(
                                display_df[[
                                    '선택', 'candidate_phrase', 'candidate_keyword', 'keyword_score', 
                                    'suggested_sentiment', 'suggested_category', 'suggested_attribute',
                                    'recommendation_reason', 'is_already_in_lexicon', 
                                    'cluster_frequency', 'global_frequency'
                                ]],
                                column_config={
                                    "선택": st.column_config.CheckboxColumn("사전 반영", default=False),
                                    "candidate_phrase": "표현(Phrase)",
                                    "candidate_keyword": "단어(Keyword)",
                                    "suggested_category": "권장 카테고리",
                                    "suggested_attribute": "권장 세부속성",
                                    "suggested_sentiment": "권장 감성"
                                },
                                disabled=["keyword_score", "recommendation_reason", "is_already_in_lexicon", "cluster_frequency", "global_frequency"],
                                use_container_width=True,
                                key="lexicon_candidate_editor"
                            )
                            confirm_submit = st.form_submit_button("✅ 선택 후보 확정")
                            if confirm_submit:
                                st.session_state['selected_lexicon_candidates'] = edited_df[edited_df["선택"] == True].copy()
                                st.success(f"총 {len(st.session_state['selected_lexicon_candidates'])}개의 후보가 확정되었습니다.")

                        if 'selected_lexicon_candidates' in st.session_state and not st.session_state['selected_lexicon_candidates'].empty:
                            selected_df = st.session_state['selected_lexicon_candidates']
                            st.subheader("📋 확정된 후보 상세")
                            st.dataframe(selected_df[['candidate_phrase', 'candidate_keyword', 'suggested_category', 'suggested_attribute', 'suggested_sentiment']], use_container_width=True)
                            
                            col_btn1, col_btn2 = st.columns(2)
                            with col_btn1:
                                st.download_button("📥 문맥 기반 사전 보강 후보 CSV 다운로드", display_df.to_csv(index=False, encoding='utf-8-sig'), "lexicon_context_candidates.csv", "text/csv")
                            
                            with col_btn2:
                                if st.button("🔄 선택 후보를 사전에 반영하고 재분석"):
                                    orig_lex_dict = load_lexicon() 
                                    enhanced_lex = copy.deepcopy(orig_lex_dict)
                                    added_for_display = []
                                    actual_added_count = 0
                                    
                                    for _, row in selected_df.iterrows():
                                        target_kw = row["candidate_phrase"] if row["candidate_phrase"] != "-" else row["candidate_keyword"]
                                        if target_kw == "-" or not target_kw: continue
                                        cat, attr, sent = row["suggested_category"], row["suggested_attribute"], row["suggested_sentiment"]
                                        if cat not in enhanced_lex: enhanced_lex[cat] = {}
                                        if attr not in enhanced_lex[cat]: enhanced_lex[cat][attr] = {"keywords": [], "positive_patterns": [], "negative_patterns": [], "insight_point": ""}
                                        if target_kw not in enhanced_lex[cat][attr]["keywords"]:
                                            enhanced_lex[cat][attr]["keywords"].append(target_kw)
                                            if "긍정" in sent: enhanced_lex[cat][attr]["positive_patterns"].append(target_kw)
                                            elif "부정" in sent: enhanced_lex[cat][attr]["negative_patterns"].append(target_kw)
                                            actual_added_count += 1
                                            added_for_display.append({"카테고리": cat, "속성": attr, "키워드": target_kw, "감성": sent, "사유": row["recommendation_reason"]})
                                    
                                    st.session_state['enhanced_lexicon'] = enhanced_lex
                                    st.session_state['new_voc_added'] = added_for_display
                                    st.session_state['old_stats'] = copy.deepcopy(stats)
                                    
                                    with st.spinner(f"신규 키워드 {actual_added_count}개를 반영하여 재분석 중..."):
                                        processor = BatchProcessor(custom_lexicon=enhanced_lex)
                                        processor.process_input(raw_df, mapping={'review_text': 'review_text', 'rating': 'rating', 'review_date': 'review_date'})
                                        re_final_df = processor.consolidate_results()
                                        st.session_state['new_stats'] = processor.generate_summary_stats(re_final_df)
                                        st.session_state['re_analyzed_df'] = re_final_df
                                    st.success(f"🎉 성공! {actual_added_count}개의 키워드가 반영되었습니다. '📈 개선 전/후 비교' 탭을 확인하세요.")
                                    st.rerun()
                        else:
                            st.download_button("📥 문맥 기반 사전 보강 후보 CSV 다운로드", display_df.to_csv(index=False, encoding='utf-8-sig'), "lexicon_context_candidates.csv", "text/csv")
                else:
                    st.info("새로운 문맥 표현이 발견되지 않았습니다.")

        with tab5:
            st.header("📋 전체 분석 데이터 조회")
            st.write(f"현재 필터링된 데이터: {len(filtered_df):,}행")
            st.dataframe(filtered_df.head(500), use_container_width=True)
            csv_data = filtered_df.to_csv(index=False, encoding='utf-8-sig')
            st.download_button(label="📊 결과 CSV 다운로드", data=csv_data, file_name=f"analysis_{datetime.now().strftime('%Y%m%d')}.csv", mime="text/csv")
        
        if tab6 is not None:
            with tab6:
                st.header("📈 사전 보강 전/후 비교 대시보드")
                old, new = st.session_state['old_stats'], st.session_state['new_stats']
                re_df = st.session_state.get('re_analyzed_df', pd.DataFrame())
                
                st.subheader("📊 핵심 지표 변화")
                c1, c2, c3 = st.columns(3)
                old_u, new_u = old.get("unclassified_count", 0), new.get("unclassified_count", 0)
                c1.metric("미분류 리뷰 수", f"{new_u}건", f"{new_u - old_u}건", delta_color="inverse")
                old_g, new_g = old.get("category_counts", {}).get("전반감성", 0), new.get("category_counts", {}).get("전반감성", 0)
                c2.metric("전반감성 리뷰 수", f"{new_g}건", f"{new_g - old_g}건", delta_color="inverse")
                
                new_voc_added = st.session_state.get('new_voc_added', [])
                new_voc_kws = [item['키워드'] for item in new_voc_added]
                
                st.markdown("---")
                col_a, col_b = st.columns(2)
                with col_a:
                    st.subheader("📝 반영된 신규 사전 후보")
                    st.dataframe(pd.DataFrame(new_voc_added), use_container_width=True)
                with col_b:
                    st.subheader("✨ 신규 매칭 리뷰 예시 (Top 10)")
                    if not re_df.empty:
                        re_full = get_flattened_df(re_df)
                        match_samples = []
                        for _, row in re_full.iterrows():
                            matched = [kw for kw in new_voc_kws if kw in str(row['keywords'])]
                            if matched:
                                match_samples.append({"리뷰 원문": row['original_review'], "매칭 키워드": ", ".join(matched), "카테고리": row['category'], "속성": row['attribute'], "감성": row['final_sentiment']})
                        if match_samples:
                            sample_df = pd.DataFrame(match_samples).drop_duplicates(subset=["리뷰 원문"])
                            st.write(f"🎯 총 {len(sample_df)}건의 리뷰가 신규 후보로 새롭게 분류되었습니다.")
                            st.dataframe(sample_df.head(10), use_container_width=True)
                        else: st.info("신규 키워드로 새롭게 분류된 리뷰가 없습니다.")
                
                st.markdown("---")
                st.subheader("📥 데이터 내보내기")
                cd1, cd2 = st.columns(2)
                with cd1: st.download_button("📥 보강된 사전 (CSV) 다운로드", dict_to_csv_data(st.session_state['enhanced_lexicon']), "enhanced_review_lexicon.csv", "text/csv")
                with cd2: st.download_button("📊 재분석 결과 (CSV) 다운로드", re_df.to_csv(index=False, encoding='utf-8-sig'), f"reanalyzed_{datetime.now().strftime('%Y%m%d')}.csv", "text/csv")
    else:
        st.warning("🚨 분석 데이터가 없습니다. 파일을 업로드하고 '샘플 분석 실행'을 눌러주세요.")

if __name__ == "__main__":
    main()
