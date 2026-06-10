import logging
from transformers import pipeline
import torch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HFSentiment:
    def __init__(self, model_name: str = "matthewburke/korean_sentiment"):
        """
        Hugging Face 감성 분석 모델을 로드합니다.
        기본 모델: matthewburke/korean_sentiment (한국어 감성 분석에 널리 사용)
        """
        self.model_name = model_name
        self.pipeline = None
        self._load_model()

    def _load_model(self):
        try:
            logger.info(f"Hugging Face 모델 로딩 중: {self.model_name}")
            # 장치 설정 (GPU 사용 가능 시 CUDA, 아니면 CPU)
            device = 0 if torch.cuda.is_available() else -1
            self.pipeline = pipeline(
                "sentiment-analysis", 
                model=self.model_name, 
                device=device
            )
            logger.info("모델 로딩 완료.")
        except Exception as e:
            logger.error(f"모델 로딩 실패: {e}")
            self.pipeline = None

    def predict(self, sentence: str) -> dict:
        """
        입력 문장의 감성을 예측합니다.
        결과: {'hf_sentiment': 'positive/negative', 'hf_score': 0.0~1.0}
        """
        if not self.pipeline:
            # 모델 로딩 실패 시 Fallback
            return {"hf_sentiment": "neutral", "hf_score": 0.0}

        try:
            result = self.pipeline(sentence)[0]
            label = result['label'].lower()
            score = result['score']

            # 모델 라벨 표준화 (LABEL_1: positive, LABEL_0: negative 등 모델마다 다를 수 있음)
            # matthewburke/korean_sentiment 기준: 'LABEL_1' is positive, 'LABEL_0' is negative
            if label == 'label_1':
                sentiment = 'positive'
            elif label == 'label_0':
                sentiment = 'negative'
            else:
                sentiment = label

            return {
                "hf_sentiment": sentiment,
                "hf_score": score
            }
        except Exception as e:
            logger.error(f"HF 예측 중 오류 발생: {e}")
            return {"hf_sentiment": "neutral", "hf_score": 0.0}

if __name__ == "__main__":
    # 간단 테스트
    hf = HFSentiment()
    print(hf.predict("정말 촉촉하고 보습력이 좋아요"))
    print(hf.predict("배송이 너무 느려서 짜증나요"))
