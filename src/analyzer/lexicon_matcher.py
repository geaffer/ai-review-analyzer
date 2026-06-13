import logging
import re
from typing import Dict, List, Any
from src.utils.lexicon_loader import load_lexicon

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LexiconMatcher:
    def __init__(self, custom_lexicon=None):
        self.lexicon = custom_lexicon if custom_lexicon is not None else load_lexicon()
        if not self.lexicon:
            logger.error("사전 데이터를 로드할 수 없어 분석을 진행할 수 없습니다.")
        
        # 부정어/불만 표현 (강한 부정)
        self.strong_neg = [
            "별로", "실망", "아쉬", "안 좋", "안좋", "효과 없", "효과없", "모르겠", 
            "건조", "끈적", "자극", "뒤집", "파손", "늦", "불편", "비싸", "미미"
        ]
        
        # 긍정 예외 (부정어가 포함되어도 긍정으로 해석해야 하는 경우)
        self.positive_exceptions = ["기대 안 했는데 좋", "기대 안했는데 좋", "생각보다 좋", "걱정했는데 괜찮"]

    def _normalize(self, text: str) -> str:
        if not text: return ""
        return re.sub(r'\s+', '', text).lower()

    def _is_match(self, pattern: str, sentence: str) -> bool:
        if pattern in sentence: return True
        norm_pattern = self._normalize(pattern)
        norm_sentence = self._normalize(sentence)
        if norm_pattern and norm_pattern in norm_sentence: return True
        parts = pattern.split()
        if len(parts) > 1:
            if all(self._normalize(p) in norm_sentence for p in parts): return True
        return False

    def analyze_sentence(self, sentence: str) -> List[Dict[str, Any]]:
        if not sentence or not isinstance(sentence, str): return []

        # 0. 시스템/메타 문구 우선 처리 (최상위)
        system_results = self._match_category_group("시스템/메타", sentence)
        if system_results:
            for r in system_results: r['is_system_meta'] = True
            return system_results

        # 우선순위 매칭을 위한 그룹별 결과 수집
        # 1. 구체 제품 속성
        product_results = []
        for main_cat in ["효능/효과", "사용감/제형", "향/사용감", "기능/지속"]:
            if main_cat in self.lexicon:
                product_results.extend(self._match_category_group(main_cat, sentence))
        
        # 2. CS/배송/포장
        service_results = []
        for main_cat in ["포장/편의", "배송/포장"]:
            if main_cat in self.lexicon:
                service_results.extend(self._match_category_group(main_cat, sentence))
        
        # 3. 구매/재구매/추천/브랜드신뢰
        loyalty_results = []
        if "전반감성" in self.lexicon:
            sub_lex = self.lexicon["전반감성"]
            for sub_attr in ["구매만족/재구매", "브랜드신뢰", "기대/사용전"]:
                if sub_attr in sub_lex:
                    loyalty_results.extend(self._match_sub_attr("전반감성", sub_attr, sub_lex[sub_attr], sentence))

        # 4. 범용 감성 (종합만족, 가성비)
        general_results = []
        if "전반감성" in self.lexicon and "종합만족" in self.lexicon["전반감성"]:
            general_results.extend(self._match_sub_attr("전반감성", "종합만족", self.lexicon["전반감성"]["종합만족"], sentence))
        if "가성비/가격" in self.lexicon:
            general_results.extend(self._match_category_group("가성비/가격", sentence))

        # --- 우선순위 로직 적용 ---
        
        # 1) 부정어 우선 감지: 부정어가 있고 예외 상황이 아니면 해당 감성 반영
        has_neg = any(nw in sentence for nw in self.strong_neg)
        is_pos_exception = any(pe in sentence for pe in self.positive_exceptions)
        
        # 최종 결과 선별
        final_results = []
        
        if product_results:
            final_results = product_results
        elif service_results:
            final_results = service_results
        elif loyalty_results:
            final_results = loyalty_results
        elif general_results:
            final_results = general_results
            
        # 결과 보정 (부정어 우선순위 및 감성 강제)
        if final_results and has_neg and not is_pos_exception:
            for r in final_results:
                if r['rule_sentiment'] == 'positive':
                    r['rule_sentiment'] = 'mixed' # 긍정으로 잡혔어도 부정어가 있으면 혼합으로 격하
        
        for r in final_results:
            r['is_system_meta'] = False
            
        return final_results

    def _match_category_group(self, main_cat: str, sentence: str) -> List[Dict[str, Any]]:
        group_results = []
        sub_attrs = self.lexicon.get(main_cat, {})
        for sub_attr, data in sub_attrs.items():
            res = self._match_sub_attr(main_cat, sub_attr, data, sentence)
            if res: group_results.extend(res)
        return group_results

    def _match_sub_attr(self, main_cat: str, sub_attr: str, data: dict, sentence: str) -> List[Dict[str, Any]]:
        matched_keywords = [kw for kw in data['keywords'] if self._is_match(kw, sentence)]
        if matched_keywords:
            matched_pos = [p for p in data['positive_patterns'] if self._is_match(p, sentence)]
            matched_neg = [n for n in data['negative_patterns'] if self._is_match(n, sentence)]
            
            if matched_pos and matched_neg: sentiment = "mixed"
            elif matched_pos: sentiment = "positive"
            elif matched_neg: sentiment = "negative"
            else: sentiment = "neutral"
            
            return [{
                "original_sentence": sentence,
                "matched_category": main_cat,
                "matched_attribute": sub_attr,
                "matched_keywords": list(set(matched_keywords)),
                "matched_positive_patterns": list(set(matched_pos)),
                "matched_negative_patterns": list(set(matched_neg)),
                "rule_sentiment": sentiment,
                "is_cs_issue": main_cat in ["배송/포장", "포장/편의"]
            }]
        return []

    def analyze_review(self, review: str) -> List[Dict[str, Any]]:
        sentences = re.split(r'[.!?\n]', review)
        sentences = [s.strip() for s in sentences if s.strip()]
        all_results = []
        for sent in sentences:
            res = self.analyze_sentence(sent)
            if res:
                all_results.extend(res)
            else:
                all_results.append({
                    "original_sentence": sent, "matched_category": "미분류", "matched_attribute": "기타",
                    "matched_keywords": [], "matched_positive_patterns": [], "matched_negative_patterns": [],
                    "rule_sentiment": "neutral", "is_cs_issue": False, "is_system_meta": False
                })
        return all_results
