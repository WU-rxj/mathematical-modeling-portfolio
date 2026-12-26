import pandas as pd
import re

df = pd.read_excel('女胎数据.xlsx')

df_cleaned = df.dropna(axis=1, how='all')
df_cleaned = df_cleaned.drop('末次月经', axis=1)
df_cleaned = df_cleaned.drop('检测日期', axis=1)

df_cleaned = df_cleaned.drop('胎儿是否健康', axis=1)

def convert_gestational_weeks(week_str):
    match = re.match(r'(\d+)w\+?(\d+)?', str(week_str))
    if match:
        weeks = int(match.group(1))
        days = int(match.group(2)) if match.group(2) else 0
        return weeks * 7 + days
    return None

df_cleaned['怀孕天数'] = df_cleaned['检测孕周'].apply(convert_gestational_weeks)
df_cleaned = df_cleaned.drop('检测孕周', axis=1) 

df_cleaned = df_cleaned[df_cleaned['GC含量'] >= 0.4]
def split_abnormal_types(row):
    types = re.findall(r'T\d+', str(row['染色体的非整倍体']))
    if not types:
        return [row]
    rows = []
    for t in types:
        new_row = row.copy()
        new_row['染色体的非整倍体'] = t
        rows.append(new_row)
    return rows

expanded_rows = []
for _, row in df_cleaned.iterrows():
    expanded_rows.extend(split_abnormal_types(row))

df_expanded = pd.DataFrame(expanded_rows)

df_expanded['IVF妊娠'] = df_expanded['IVF妊娠'].map({'自然受孕': 1, 'IVF（试管婴儿）': 0})


df_expanded.to_excel('处理后的女胎数据.xlsx', index=False)
