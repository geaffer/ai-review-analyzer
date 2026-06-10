import pandas as pd
import re
import os
from datetime import datetime
import logging
import io

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_review_file(file_input) -> pd.DataFrame:
    """
    파일 경로(str) 또는 파일 객체(BytesIO)를 받아 DataFrame으로 반환합니다.
    """
    # 파일 이름 추출 (경로인 경우와 업로드 객체인 경우 대응)
    file_name = file_input if isinstance(file_input, str) else getattr(file_input, 'name', 'file.csv')
    ext = os.path.splitext(file_name)[1].lower()
    
    try:
        if ext == '.csv':
            # 업로드 객체인 경우 위치 초기화 필요할 수 있음
            if hasattr(file_input, 'seek'): file_input.seek(0)
            return pd.read_csv(file_input, encoding='utf-8-sig')
        elif ext in ['.xlsx', '.xls']:
            if hasattr(file_input, 'seek'): file_input.seek(0)
            return pd.read_excel(file_input)
        else:
            raise ValueError(f"지원하지 않는 파일 형식입니다: {ext}")
    except Exception as e:
        logger.error(f"파일 로드 중 오류 발생: {e}")
        return pd.DataFrame()

def infer_column_mapping(df: pd.DataFrame) -> dict:
    """
    DataFrame의 컬럼명을 분석하여 리뷰 분석에 필요한 표준 컬럼으로 매핑합니다.
    """
    candidates = {
        "review_text": ["Content", "리뷰내용", "상품평", "리뷰", "Review", "review", "text", "body", "내용"],
        "rating": ["Satisfaction", "평점", "별점", "rating", "score", "만족도"],
        "review_date": ["Date", "작성일", "등록일", "작성 날짜", "created_at", "review_date"],
        "user_id": ["User ID", "아이디", "작성자", "user_id", "nickname", "닉네임"],
        "product_name": ["상품명", "product_name", "item_name", "제품명"],
        "option_name": ["옵션명", "option_name", "option", "옵션"]
    }
    
    mapping = {}
    actual_columns = df.columns.tolist()
    
    for standard_key, candidate_list in candidates.items():
        matched_col = None
        for col in actual_columns:
            clean_col = str(col).strip().lower()
            clean_candidates = [str(c).strip().lower() for c in candidate_list]
            
            if clean_col in clean_candidates:
                matched_col = col
                break
        
        mapping[standard_key] = matched_col
        
    return mapping

def clean_rating(value) -> float:
    if pd.isna(value): return 0.0
    str_val = str(value).strip()
    match = re.search(r"(\d+\.?\d*)", str_val)
    if match: return float(match.group(1))
    return 0.0

def clean_date(value) -> str:
    if pd.isna(value): return ""
    if isinstance(value, datetime): return value.strftime("%Y-%m-%d")
    
    str_val = str(value).strip()
    match = re.search(r"(\d{4}[.\-/]\d{1,2}[.\-/]\d{1,2})", str_val)
    if match:
        date_str = match.group(1).replace('.', '-').replace('/', '-')
        try:
            parts = date_str.split('-')
            return f"{parts[0]}-{int(parts[1]):02d}-{int(parts[2]):02d}"
        except:
            return date_str
    return str_val

def normalize_review_dataframe(df: pd.DataFrame, column_mapping: dict) -> pd.DataFrame:
    """
    매핑 정보를 바탕으로 DataFrame 컬럼명을 표준화하고 데이터를 정제합니다.
    """
    new_df = pd.DataFrame()
    
    mapping_rev = {v: k for k, v in column_mapping.items() if v}
    
    for actual_col, standard_key in mapping_rev.items():
        if actual_col not in df.columns: continue
        
        if standard_key == "review_text":
            new_df["review_text"] = df[actual_col].astype(str)
        elif standard_key == "rating":
            new_df["rating"] = df[actual_col].apply(clean_rating)
        elif standard_key == "review_date":
            new_df["review_date"] = df[actual_col].apply(clean_date)
        elif standard_key in ["user_id", "product_name", "option_name"]:
            new_df[standard_key] = df[actual_col].astype(str)
            
    return new_df
