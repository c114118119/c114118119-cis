import pandas as pd
import numpy as np

RANDOM_SEED = 42  # 固定 seed，任何隨機步驟都要用它，確保可重現
np.random.seed(RANDOM_SEED)

df = pd.read_csv("credit-dirty.csv", dtype=str, keep_default_na=False)

# TODO 逐欄檢查：每一欄都看過缺值、型別、格式、範圍、唯一性、類別是否一致。
print("原始資料筆數：", len(df))

for col in df.columns:
    print("\n欄位：", col)
    print("資料型別：", df[col].dtype)
    print("空白筆數：", df[col].str.strip().eq("").sum())
    print("資料分布：")
    print(df[col].value_counts(dropna=False))

#      檢查結果寫進 decision_log.md 第一張表——檢查過但不需要處理的欄位也要列。
# TODO 依 decision_log.md 訂的規則逐欄處理。
#      有排除或隔離資料列的話，要印出筆數與原因，不要「安靜地」丟掉。

# 輸出檔案必須包含 ID, PAY_0, default（系統會檢查），
# 其他欄位也要留著（不要整欄刪掉）；各欄的型別與範圍要符合「欄位規格」檔。
# ID 清洗
missing_id = df["ID"].str.strip().eq("")
print("隔離缺少 ID 筆數：", missing_id.sum())
df = df.loc[~missing_id].copy()

# 移除完全重複的資料
before = len(df)
df = df.drop_duplicates()
print("移除完全重複筆數：", before - len(df))

# 隔離剩餘重複 ID
duplicate_id = df["ID"].duplicated(keep=False)
print("隔離重複 ID 筆數：", duplicate_id.sum())
df = df.loc[~duplicate_id].copy()
# AGE 清洗
age = pd.to_numeric(df["AGE"], errors="coerce")
df["AGE"] = age.where(
age.between(18, 100) & (age % 1 == 0)
).astype("Int64")

# MARITAL_STATUS 清洗
status = df["MARITAL_STATUS"].str.strip().str.lower()
df["MARITAL_STATUS"] = status.where(
status.isin(["single", "married", "divorced"])
)

# PAY_0 清洗
pay = df["PAY_0"].str.strip().str.lower()
pay = pay.replace("late", "1")
pay = pd.to_numeric(pay, errors="coerce")
df["PAY_0"] = pay.where(
pay.between(-2, 9) & (pay % 1 == 0)
).astype("Int64")

# BILL_AMT1 清洗
bill = df["BILL_AMT1"].str.strip()
bill = bill.replace("", "0")
df["BILL_AMT1"] = pd.to_numeric(bill, errors="coerce")

# default 保留原始數值
df["default"] = df["default"].astype("Int64")

# signup_at 清洗
def clean_date(value):
    try:
        date = pd.Timestamp(value)
        if pd.isna(date):
            return None
        if date.tzinfo is None:
            date = date.tz_localize("Asia/Taipei")
        return date.tz_convert("UTC").isoformat()
    except (ValueError, TypeError):
        return None

df["signup_at"] = df["signup_at"].apply(clean_date)

# LEAK_FUTURE_DEFAULT 保留供稽核
df["LEAK_FUTURE_DEFAULT"] = df["LEAK_FUTURE_DEFAULT"].astype("Int64")

# 檢查缺漏率
missing_rate = df[["ID", "PAY_0", "default"]].isna().any(axis=1).mean()

print("清洗後資料筆數：", len(df))
print("缺漏率：", missing_rate * 100, "%")
print("ID 是否唯一：", df["ID"].is_unique)

if missing_rate < 0.2:
    print("缺漏率驗收通過")
else:
    print("缺漏率驗收未通過")

df.to_csv("credit-clean.csv", index=False)
