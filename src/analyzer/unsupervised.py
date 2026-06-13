import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
import logging
import re

logger = logging.getLogger(__name__)

# 단독으로 나왔을 때 무조건 제외할 단어 (의미 없는 연결어 등)
STRICT_EXCLUDE_SINGLE = {
    "합니다", "효과는", "없지만", "지났는데", "세번째", "완전", "쓰고", "있어요", "같아요", 
    "너무", "그냥", "아직", "제품", "사용", "구매", "조아요", "좋아요", "진짜", "정말", 
    "하고", "하나", "많이", "리뷰", "배송", "포장", "감사", "최고", "추천", "다음에", "다시", "샀어요"
}

# 단독으로 나와도 허용할 고부가가치 도메인 키워드
HIGH_IMPACT_SINGLE = {
    "눈시림", "속건조", "끈적임", "떡짐", "밀림", "광채", "백탁", "따가움", "자극", "재구매", "인생템"
}

def preprocess_text_list(texts):
    """빈 문장, 결측값, 너무 짧은 문장 제외"""
    cleaned_texts = []
    for text in texts:
        if pd.isna(text):
            continue
        text_str = str(text).strip()
        if len(text_str) < 3:
            continue
        cleaned_texts.append(text_str)
    return cleaned_texts

def extract_lexicon_keywords(lexicon):
    """기존 사전에 있는 모든 키워드를 집합으로 추출"""
    kw_set = set()
    for main_cat, sub_dict in lexicon.items():
        for sub_attr, details in sub_dict.items():
            kw_set.update([str(k).strip() for k in details.get('keywords', [])])
    return kw_set

def infer_context_metadata(phrase, lexicon):
    """문구 패턴을 분석하여 카테고리, 속성, 감성을 자동 추정"""
    phrase = phrase.replace(" ", "")
    
    # 1. 효과 관련 패턴
    if any(p in phrase for p in ["효과는없지만", "효과는아직", "효과는모르겠", "효과가없는"]):
        return "효능/효과", "효과 미체감/효과 불확실", "중립/부정"
    if any(p in phrase for p in ["효과가있는", "효과를기대", "효과가좋"]):
        return "효능/효과", "효과 기대/체감", "긍정"
    
    # 2. 구매행동/재구매 관련
    if any(p in phrase for p in ["항상쓰는", "계속쓰는", "꾸준히쓰는"]):
        return "구매행동", "장기 사용/재구매", "긍정"
    if any(p in phrase for p in ["세번째구매", "두번째구매", "재구매"]):
        return "구매행동", "반복 구매", "긍정"
        
    # 3. 피부 상태 관련
    if any(p in phrase for p in ["피부가깨끗", "얼굴이환해", "피부가맑아", "피부가좋아"]):
        return "효능/효과", "피부결/톤 개선", "긍정"
    if any(p in phrase for p in ["피부가따가", "피부가뒤집", "얼굴이따가", "살짝따가"]):
        return "자극/트러블", "자극감", "부정"
        
    # 4. 사용감 관련
    if any(p in phrase for p in ["끈적이지", "흡수가빠"]):
        return "사용감/제형", "사용감 만족", "긍정"
    if any(p in phrase for p in ["발림성이좋"]):
        return "사용감/제형", "발림성 만족", "긍정"
    if any(p in phrase for p in ["밀림이있", "떡짐이있"]):
        return "사용감/제형", "사용감 불만족", "부정"

    # 5. 기존 사전 기반 추론 (Fallback)
    for main_cat, sub_dict in lexicon.items():
        for sub_attr, details in sub_dict.items():
            for kw in details.get('keywords', []):
                if kw in phrase:
                    # 감성은 키워드 종류에 따라 추정 (긍정표현/부정표현 매칭은 생략하고 키워드 매칭만)
                    return main_cat, sub_attr, "추정필요"
                    
    return "미분류", "신규 VOC 후보", "중립"

def get_smart_candidates(texts, tfidf_matrix, feature_names, labels, lexicon, n_clusters, mode_name=""):
    """개선된 문맥 표현 중심 후보 생성 로직"""
    lexicon_kws = extract_lexicon_keywords(lexicon)
    global_counts = (tfidf_matrix > 0).sum(axis=0).A1
    total_docs = tfidf_matrix.shape[0]
    
    candidates = []
    
    for i in range(n_clusters):
        cluster_indices = [idx for idx, label in enumerate(labels) if label == i]
        if not cluster_indices: continue
        
        cluster_matrix = tfidf_matrix[cluster_indices]
        cluster_counts = (cluster_matrix > 0).sum(axis=0).A1
        cluster_size = len(cluster_indices)
        mean_tfidf = cluster_matrix.mean(axis=0).A1
        
        # 상위 40개 후보 검토
        top_indices = mean_tfidf.argsort()[::-1][:40]
        
        for idx in top_indices:
            raw_text = feature_names[idx].strip()
            words = raw_text.split()
            is_phrase = len(words) > 1
            
            # 필터링 로직 강화
            if not is_phrase:
                if raw_text in STRICT_EXCLUDE_SINGLE: continue
                if len(raw_text) < 2: continue
                if raw_text not in HIGH_IMPACT_SINGLE:
                    # 단독 단어 중 고부가가치 키워드가 아니면 우선 제외 대상 (UI에서 필터링 가능하도록 표시)
                    pass
            
            is_in_lexicon = raw_text in lexicon_kws
            cluster_ratio = cluster_counts[idx] / cluster_size
            global_ratio = global_counts[idx] / total_docs
            keyword_score = cluster_ratio / (global_ratio + 0.01)
            
            # 메타데이터 추정
            cat, attr, sentiment = infer_context_metadata(raw_text, lexicon)
            
            # 추천 사유 생성
            reason = "통계적 유의 표현"
            if "효과" in raw_text: reason = "효과 체감 여부와 관련된 신규 VOC 후보"
            elif any(p in raw_text for p in ["구매", "쓰는", "재구"]): reason = "장기 사용/재구매 가능성을 나타내는 표현"
            elif any(p in raw_text for p in ["피부", "얼굴"]): reason = "피부 상태 변화와 관련된 표현"
            elif any(p in raw_text for p in ["따가", "자극", "뒤집"]): reason = "자극/불편감 가능성이 있는 표현"
            elif not is_in_lexicon: reason = "기존 사전에 없는 표현이며 특정 클러스터에서 반복 등장"

            evidence = []
            for t_idx in cluster_indices:
                if raw_text in texts[t_idx]:
                    evidence.append(texts[t_idx])
                    if len(evidence) >= 2: break

            candidates.append({
                "candidate_phrase": raw_text if is_phrase else "-",
                "candidate_keyword": raw_text if not is_phrase else "-",
                "is_phrase": is_phrase,
                "keyword_score": round(keyword_score, 2),
                "cluster_frequency": f"{cluster_counts[idx]}/{cluster_size}",
                "global_frequency": f"{global_counts[idx]}/{total_docs}",
                "source_cluster_id": i + 1,
                "evidence_reviews": evidence,
                "is_already_in_lexicon": "Yes" if is_in_lexicon else "No",
                "recommendation_reason": reason,
                "suggested_category": cat,
                "suggested_attribute": attr,
                "suggested_sentiment": sentiment,
                "cluster_freq_num": cluster_counts[idx] # 정렬용
            })
            
    df_cand = pd.DataFrame(candidates)
    if not df_cand.empty:
        # 정렬: 1순위 Phrase 여부, 2순위 점수, 3순위 클러스터 빈도
        df_cand['priority'] = df_cand['is_phrase'].apply(lambda x: 1 if x else 2)
        df_cand = df_cand.sort_values(["priority", "keyword_score", "cluster_freq_num"], ascending=[True, False, False])
        df_cand = df_cand.drop_duplicates(subset=["candidate_phrase", "candidate_keyword"])
        df_cand = df_cand.drop(columns=['cluster_freq_num'])
    
    return df_cand

def cluster_after_classification(df, lexicon, target_filter=None, n_clusters=5):
    """모드 1: 사전 분류 후 클러스터링"""
    if target_filter is not None:
        filtered_df = df[df['sentiment_attribute'].isin(target_filter)].copy()
    else:
        filtered_df = df[df['sentiment_attribute'].isin(['미분류', '기타'])].copy()

    if len(filtered_df) < n_clusters * 2:
        return None, None, f"분석 대상 데이터가 부족합니다."

    texts = preprocess_text_list(filtered_df['review_content'].tolist())
    if len(texts) < n_clusters: return None, None, "유효한 텍스트 부족"

    vectorizer = TfidfVectorizer(token_pattern=r'[가-힣a-zA-Z0-9]{2,}', ngram_range=(1, 3), max_df=0.6, min_df=2)
    try:
        tfidf_matrix = vectorizer.fit_transform(texts)
        feature_names = vectorizer.get_feature_names_out()
        labels = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(tfidf_matrix)
    except: return None, None, "분석 실패"

    results = []
    for i in range(n_clusters):
        indices = [idx for idx, label in enumerate(labels) if label == i]
        cluster_texts = [texts[idx] for idx in indices]
        mean_tfidf = tfidf_matrix[indices].mean(axis=0).A1
        top_kws = [feature_names[idx] for idx in mean_tfidf.argsort()[::-1][:5]]
        results.append({
            "cluster_id": i + 1, "review_count": len(indices), "top_keywords": ", ".join(top_kws),
            "matched_category": "미분류/기타 탐색", "matched_attribute": "다양함",
            "representative_reviews": sorted(cluster_texts, key=len)[len(cluster_texts)//2 : len(cluster_texts)//2 + 2],
            "is_new_voc_candidate": True
        })

    df_candidates = get_smart_candidates(texts, tfidf_matrix, feature_names, labels, lexicon, n_clusters)
    return pd.DataFrame(results), df_candidates, None

def cluster_before_classification(df, lexicon, n_clusters=5):
    """모드 2: 전체 리뷰 클러스터링 후 사전 매칭"""
    texts = preprocess_text_list(df['review_content'].tolist())
    if len(texts) < n_clusters * 2: return None, None, "데이터 부족"

    vectorizer = TfidfVectorizer(token_pattern=r'[가-힣a-zA-Z0-9]{2,}', ngram_range=(1, 3), max_df=0.6, min_df=2)
    try:
        tfidf_matrix = vectorizer.fit_transform(texts)
        feature_names = vectorizer.get_feature_names_out()
        labels = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(tfidf_matrix)
    except: return None, None, "분석 실패"

    results = []
    for i in range(n_clusters):
        indices = [idx for idx, label in enumerate(labels) if label == i]
        cluster_texts = [texts[idx] for idx in indices]
        mean_tfidf = tfidf_matrix[indices].mean(axis=0).A1
        top_kws = [feature_names[idx] for idx in mean_tfidf.argsort()[::-1][:5]]
        
        # 카테고리 매칭 (기존 로직 사용)
        from src.analyzer.unsupervised import match_lexicon_to_keywords
        cat, attr, is_new = match_lexicon_to_keywords(top_kws, lexicon)
        
        results.append({
            "cluster_id": i + 1, "review_count": len(indices), "top_keywords": ", ".join(top_kws),
            "matched_category": cat, "matched_attribute": attr,
            "representative_reviews": sorted(cluster_texts, key=len)[len(cluster_texts)//2 : len(cluster_texts)//2 + 2],
            "is_new_voc_candidate": is_new
        })

    df_candidates = get_smart_candidates(texts, tfidf_matrix, feature_names, labels, lexicon, n_clusters)
    return pd.DataFrame(results), df_candidates, None

def match_lexicon_to_keywords(keywords, lexicon):
    matched_cats = []
    matched_attrs = []
    for kw in keywords:
        for main_cat, sub_dict in lexicon.items():
            for sub_attr, details in sub_dict.items():
                if kw in details.get('keywords', []):
                    matched_cats.append(main_cat)
                    matched_attrs.append(sub_attr)
    if not matched_cats: return "미분류", "신규 VOC 후보", True
    return max(set(matched_cats), key=matched_cats.count), max(set(matched_attrs), key=matched_attrs.count), False
