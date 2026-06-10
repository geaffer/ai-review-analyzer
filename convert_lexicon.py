import pandas as pd
import os

file_path = 'ai-review-analyzer/data/리뷰사전 수정본.xlsx'
xl = pd.ExcelFile(file_path)

# 1. 리뷰 단어 사전 처리
sheet_name_review = [s for s in xl.sheet_names if "리뷰" in s and "사전" in s][0]
df_all = pd.read_excel(file_path, sheet_name=sheet_name_review, header=None)

# '대분류'가 포함된 행 찾기
header_row_idx = -1
for i, row in df_all.iterrows():
    if any('대분류' in str(x) for x in row.values):
        header_row_idx = i
        break

if header_row_idx == -1: header_row_idx = 1

# 헤더 이후의 데이터만 읽음 (헤더 포함 안 함)
df_data = pd.read_excel(file_path, sheet_name=sheet_name_review, skiprows=header_row_idx + 1, header=None)

# 컬럼 위치 추정 (첫 번째 컬럼이 비어있을 수 있으므로 유동적 처리)
# 대분류가 보통 1번 또는 2번 컬럼 (0-indexed)
# 아까 Headers 출력에서 0번이 nan이었으므로 1번부터 시작할 가능성 높음
# Headers: [nan, '대분류', '세부속성', '주요키워드', '긍정표현', '부정표현', '해석포인트']

# 실제 데이터 컬럼 개수에 맞춰 매핑
df_review = pd.DataFrame()

# nan 컬럼 제거 (앞부분)
start_col = 0
while start_col < len(df_data.columns) and df_data.iloc[:, start_col].isna().all():
    start_col += 1

# 매핑 (순서대로)
df_review['대분류'] = df_data.iloc[:, start_col]
df_review['세부속성'] = df_data.iloc[:, start_col + 1]
df_review['주요키워드'] = df_data.iloc[:, start_col + 2]
df_review['긍정표현'] = df_data.iloc[:, start_col + 3]
df_review['부정표현'] = df_data.iloc[:, start_col + 4]
if len(df_data.columns) > start_col + 5:
    df_review['해석포인트'] = df_data.iloc[:, start_col + 5]
else:
    df_review['해석포인트'] = ""

# 병합셀 처리
df_review['대분류'] = df_review['대분류'].ffill()
df_review['세부속성'] = df_review['세부속성'].ffill()

# 키워드 보강
def enhance_keywords(row):
    kw = str(row['주요키워드']) if not pd.isna(row['주요키워드']) else ""
    attr = str(row['세부속성']) if not pd.isna(row['세부속성']) else ""
    if "배송" in attr and "배송" not in kw:
        if kw and kw != "nan": kw += ", 배송"
        else: kw = "배송"
    return kw

df_review['주요키워드'] = df_review.apply(enhance_keywords, axis=1)

# 정제
df_review = df_review[df_review['주요키워드'].notna() & (df_review['주요키워드'] != "nan")]
df_review.to_csv('ai-review-analyzer/data/review_lexicon.csv', index=False, encoding='utf-8-sig')
print(f"Saved review_lexicon.csv with {len(df_review)} rows.")

# 2. 부정어 사전 처리
sheet_name_neg = [s for s in xl.sheet_names if "부정" in s and "사전" in s][0]
df_neg_all = pd.read_excel(file_path, sheet_name=sheet_name_neg, header=None)
header_row_neg = -1
for i, row in df_neg_all.iterrows():
    if any('부정' in str(x) or '단어' in str(x) for x in row.values):
        header_row_neg = i
        break
if header_row_neg != -1:
    df_neg = pd.read_excel(file_path, sheet_name=sheet_name_neg, skiprows=header_row_neg + 1)
else:
    df_neg = pd.read_excel(file_path, sheet_name=sheet_name_neg)
df_neg.to_csv('ai-review-analyzer/data/negative_lexicon.csv', index=False, encoding='utf-8-sig')
