import logging
from typing import Dict, List, Any
from src.analyzer.lexicon_matcher import LexiconMatcher
from src.analyzer.hf_sentiment import HFSentiment

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EnsembleAnalyzer:
    def __init__(self, custom_lexicon=None):
        self.matcher = LexiconMatcher(custom_lexicon=custom_lexicon)
        self.hf_analyzer = HFSentiment()

    def analyze_sentence(self, sentence: str) -> Dict[str, Any]:
        """
        사전 기반 분석과 HF 모델 결과를 결합하여 '문장 단위' 최종 결과를 도출합니다.
        """
        rule_results = self.matcher.analyze_sentence(sentence)
        hf_result = self.hf_analyzer.predict(sentence)
        hf_sentiment = hf_result['hf_sentiment']
        hf_score = hf_result['hf_score']

        if not rule_results:
            return {
                "original_sentence": sentence,
                "rule_sentiment": "neutral",
                "hf_sentiment": hf_sentiment,
                "hf_score": hf_score,
                "final_sentiment": hf_sentiment,
                "sentiment_reason": "No lexicon match, using HF model result",
                "matched_categories": [],
                "matched_attributes": [],
                "matched_keywords": [],
                "is_cs_issue": False,
                "product_sentiment": hf_sentiment,
                "cs_sentiment": None
            }

        matched_categories = []
        matched_attributes = []
        matched_keywords = set()
        is_cs_issue = False
        
        cs_sentiments = []
        product_sentiments = []

        # 문장 내에 걸린 모든 속성 추출 및 카테고리별 감성 분리
        for res in rule_results:
            if res['matched_category'] not in matched_categories:
                matched_categories.append(res['matched_category'])
            if res['matched_attribute'] not in matched_attributes:
                matched_attributes.append(res['matched_attribute'])
            matched_keywords.update(res['matched_keywords'])
            
            if res['is_cs_issue']:
                is_cs_issue = True
                cs_sentiments.append(res['rule_sentiment'])
            else:
                product_sentiments.append(res['rule_sentiment'])

        # --- CS 감성 결정 로직 ---
        cs_final = None
        if is_cs_issue:
            if "negative" in cs_sentiments:
                cs_final = "negative"
            elif "mixed" in cs_sentiments:
                cs_final = "mixed"
            elif "positive" in cs_sentiments:
                cs_final = "positive"
            else:
                cs_final = "neutral" # CS 키워드만 있고 패턴이 없을 때

        # --- 제품 감성 결정 로직 ---
        product_final = None
        if product_sentiments:
            if "negative" in product_sentiments and "positive" in product_sentiments:
                product_final = "mixed"
            elif "mixed" in product_sentiments:
                product_final = "mixed"
            elif "negative" in product_sentiments:
                product_final = "negative"
            elif "positive" in product_sentiments:
                product_final = "positive"
            else:
                product_final = hf_sentiment # 제품 키워드만 매칭 시 HF 모델 활용
        else:
            if not is_cs_issue:
                product_final = hf_sentiment

        # --- 전체 문장의 Rule 기반 감성 요약 ---
        all_rule_sents = cs_sentiments + product_sentiments
        if "negative" in all_rule_sents and "positive" in all_rule_sents:
            overall_rule_sent = "mixed"
        elif "mixed" in all_rule_sents:
            overall_rule_sent = "mixed"
        elif "negative" in all_rule_sents:
            overall_rule_sent = "negative"
        elif "positive" in all_rule_sents:
            overall_rule_sent = "positive"
        else:
            overall_rule_sent = "neutral"

        # --- 최종 감성(final_sentiment) 앙상블 ---
        final_sentiment = hf_sentiment
        reason = "Using HF model result as default"

        # CS이슈와 제품 긍부정이 혼재하는 경우 (예: "배송은 늦었지만 제품은 좋아요")
        if is_cs_issue and cs_final == "negative" and product_final == "positive":
            final_sentiment = "mixed"
            reason = "CS issue (negative) and Product (positive) -> mixed"
        elif overall_rule_sent == "mixed":
            final_sentiment = "mixed"
            reason = "Lexicon detected both positive and negative patterns (mixed)"
        elif overall_rule_sent in ["positive", "negative"]:
            final_sentiment = overall_rule_sent
            reason = f"Strong lexicon match ({overall_rule_sent}) overrides HF model"
        else:
            reason = f"Lexicon neutral, following HF model result ({hf_sentiment})"

        # 보수적 판단 (제품 리뷰 개선을 위해 긍정 오류 방지)
        if overall_rule_sent == "negative" and hf_sentiment == "positive":
            final_sentiment = "mixed"
            reason = "Conflict: Lexicon negative vs HF positive. Marked as mixed for safety."

        return {
            "original_sentence": sentence,
            "rule_sentiment": overall_rule_sent,
            "hf_sentiment": hf_sentiment,
            "hf_score": hf_score,
            "final_sentiment": final_sentiment,
            "sentiment_reason": reason,
            "matched_categories": matched_categories,
            "matched_attributes": matched_attributes,
            "matched_keywords": list(matched_keywords),
            "is_cs_issue": is_cs_issue,
            "product_sentiment": product_final,
            "cs_sentiment": cs_final
        }

    def analyze_review(self, review: str) -> List[Dict[str, Any]]:
        import re
        sentences = re.split(r'[.!?\n]', review)
        sentences = [s.strip() for s in sentences if s.strip()]
        return [self.analyze_sentence(sent) for sent in sentences]
