import pandas as pd
import numpy as np
import sys
import os
import re

os.environ['PYTHONIOENCODING'] = 'utf-8'
if sys.platform.startswith('win'):
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.detach())

def clean_nipt_data(df):
    df_clean = df.copy()

    def convert_gestational_week(week_str):
        
        try:
            if pd.isna(week_str):
                return np.nan
            week_str = str(week_str).strip().lower()

            week_match = re.search(r'(\d+)w', week_str)
            day_match = re.search(r'[+\.](\d+)', week_str)
            
            if week_match:
                weeks = float(week_match.group(1))
                days = float(day_match.group(1)) if day_match else 0
                return weeks + days/7.0
            else:
                return float(week_str)
        except:
            return np.nan
    
    df_clean['检测孕周_数值'] = df_clean['检测孕周'].apply(convert_gestational_week)
 
    df_clean['怀孕次数_数值'] = df_clean['怀孕次数'].replace('≥3', 3)
    df_clean['怀孕次数_数值'] = pd.to_numeric(df_clean['怀孕次数_数值'], errors='coerce')

    df_clean['IVF妊娠'] = df_clean['IVF妊娠'].apply(
        lambda x: 1 if x == '自然受孕' else 0
    )

    columns_to_drop = [
        '末次月经', '检测日期', '检测孕周',
        '13号染色体的Z值', '18号染色体的Z值', '21号染色体的Z值',
        '13号染色体的GC含量', '18号染色体的GC含量', '21号染色体的GC含量',
        '染色体的非整倍体'
    ]
    columns_to_drop = [col for col in columns_to_drop if col in df_clean.columns]
    df_clean.drop(columns=columns_to_drop, inplace=True, errors='ignore')
 
    df_clean = df_clean.dropna(subset=['Y染色体浓度', '孕妇BMI', 'GC含量', '检测孕周_数值']).copy()
    
    y_concentration_threshold = 0
    df_male = df_clean[df_clean['Y染色体浓度'] >= y_concentration_threshold].copy()

    gc_lower, gc_upper = 0.3995, 0.60
    df_male = df_male[(df_male['GC含量'] >= gc_lower) & (df_male['GC含量'] <= gc_upper)].copy()
  
    bmi_lower, bmi_upper = 15, 50
    df_male = df_male[(df_male['孕妇BMI'] >= bmi_lower) & (df_male['孕妇BMI'] <= bmi_upper)].copy()
    
    return df_male

if __name__ == "__main__":
    file_path = '附件.xlsx' 
    df = pd.read_excel(file_path)
    df_male_cleaned = clean_nipt_data(df)
    
    output_file = 'cleaned_data.xlsx'
    df_male_cleaned.to_excel(output_file, index=False)