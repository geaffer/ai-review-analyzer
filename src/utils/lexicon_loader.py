import pandas as pd
import logging
from typing import Dict, List, Any
from config.settings import LEXICON_PATH

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_lexicon(file_path: str = LEXICON_PATH) -> Dict[str, Dict[str, Any]]:
    """
    CSV 형태의 리뷰 사전을 읽어서 계층형 Python dictionary로 변환합니다.
    구조:
    {
        "대분류": {
            "세부속성": {
                "keywords": ["키워드1", "키워드2"],
                "positive_patterns": ["패턴1", "패턴2"],
                "negative_patterns": ["패턴1", "패턴2"],
                "insight_point": "해석포인트"
            }
        }
    }
    """
    try:
        # 한글 인코딩 대응 (UTF-8 with BOM)
        df = pd.read_csv(file_path, encoding='utf-8-sig')
        
        # 필수 컬럼 확인
        required_cols = {'대분류', '세부속성', '주요키워드', '긍정표현', '부정표현', '해석포인트'}
        if not required_cols.issubset(df.columns):
            raise ValueError(f"CSV 파일에 필수 컬럼이 누락되었습니다: {required_cols - set(df.columns)}")
        
        lexicon_dict = {}
        
        for _, row in df.iterrows():
            main_cat = row['대분류'].strip()
            sub_attr = row['세부속성'].strip()
            
            # 콤마로 구분된 리스트 처리 함수
            def split_items(text):
                if pd.isna(text) or not str(text).strip():
                    return []
                return [item.strip() for item in str(text).split(',') if item.strip()]

            # 계층 구조 생성
            if main_cat not in lexicon_dict:
                lexicon_dict[main_cat] = {}
            
            lexicon_dict[main_cat][sub_attr] = {
                "keywords": split_items(row['주요키워드']),
                "positive_patterns": split_items(row['긍정표현']),
                "negative_patterns": split_items(row['부정표현']),
                "insight_point": str(row['해석포인트']).strip() if not pd.isna(row['해석포인트']) else ""
            }
        
        total_sub_attrs = sum(len(sub_cats) for sub_cats in lexicon_dict.values())
        logger.info(f"성공적으로 계층형 사전을 로드했습니다. (대분류: {len(lexicon_dict)}개, 세부속성: {total_sub_attrs}개)")
        return lexicon_dict

    except FileNotFoundError:
        logger.error(f"사전 파일을 찾을 수 없습니다: {file_path}")
        return {}
    except Exception as e:
        logger.error(f"사전 로드 중 오류 발생: {e}")
        return {}

if __name__ == "__main__":
    # 내부 테스트용
    lexicon = load_lexicon()
    import json
    print(json.dumps(lexicon, indent=2, ensure_ascii=False))
