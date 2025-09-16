# src/build_dataset.py
import pandas as pd
import os
import numpy as np

RAW_PATH = "../data/raw/"
OUTPUT_PATH = "../data/train_dataset.csv"

def build_training_data():
    # -------------------------
    # Load all CSVs
    # -------------------------
    users = pd.read_csv(os.path.join(RAW_PATH, "user_list.csv"))
    coupons_train = pd.read_csv(os.path.join(RAW_PATH, "coupon_list_train.csv"))
    coupons_test = pd.read_csv(os.path.join(RAW_PATH, "coupon_list_test.csv"))
    coupon_detail_train = pd.read_csv(os.path.join(RAW_PATH, "coupon_detail_train.csv"))
    coupon_area_train = pd.read_csv(os.path.join(RAW_PATH, "coupon_area_train.csv"))
    coupon_area_test = pd.read_csv(os.path.join(RAW_PATH, "coupon_area_test.csv"))
    prefectures = pd.read_csv(os.path.join(RAW_PATH, "prefecture_locations.csv"))

    # Combine coupon area and coupon list (train + test)
    coupon_area_all = pd.concat([coupon_area_train, coupon_area_test], ignore_index=True)
    coupons_all = pd.concat([coupons_train, coupons_test], ignore_index=True)

    # -------------------------
    # Positive samples
    # -------------------------
    purchases = coupon_detail_train.merge(users, on="USER_ID_hash", how="left")
    purchases = purchases.merge(coupons_all, on="COUPON_ID_hash", how="left")

    # Merge area info safely
    purchases = purchases.merge(
        coupon_area_all[['COUPON_ID_hash', 'PREF_NAME']],
        on='COUPON_ID_hash',
        how='left'
    )

    # Fill missing PREF_NAME
    if 'PREF_NAME' not in purchases.columns:
        purchases['PREF_NAME'] = 'UNKNOWN'
    else:
        purchases['PREF_NAME'] = purchases['PREF_NAME'].fillna('UNKNOWN')

    # Merge prefecture locations
    purchases = purchases.merge(prefectures, on='PREF_NAME', how='left', suffixes=('', '_pref'))

    purchases["PURCHASED"] = 1

    # -------------------------
    # Negative samples
    # -------------------------
    n_negatives = len(purchases)
    neg_users = np.random.choice(users["USER_ID_hash"], n_negatives)
    neg_coupons = np.random.choice(coupons_all["COUPON_ID_hash"], n_negatives)

    negative_samples = pd.DataFrame({
        "USER_ID_hash": neg_users,
        "COUPON_ID_hash": neg_coupons
    })

    # Merge user and coupon info
    negative_samples = negative_samples.merge(users, on="USER_ID_hash", how="left")
    negative_samples = negative_samples.merge(coupons_all, on="COUPON_ID_hash", how="left")

    # Merge area info safely
    negative_samples = negative_samples.merge(
        coupon_area_all[['COUPON_ID_hash', 'PREF_NAME']],
        on='COUPON_ID_hash',
        how='left'
    )
    if 'PREF_NAME' not in negative_samples.columns:
        negative_samples['PREF_NAME'] = 'UNKNOWN'
    else:
        negative_samples['PREF_NAME'] = negative_samples['PREF_NAME'].fillna('UNKNOWN')

    negative_samples = negative_samples.merge(prefectures, on='PREF_NAME', how='left', suffixes=('', '_pref'))

    negative_samples["PURCHASED"] = 0

    # -------------------------
    # Combine positive & negative
    # -------------------------
    train_df = pd.concat([purchases, negative_samples], ignore_index=True)

    # Randomize to avoid sorted bias
    train_df = train_df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Keep only relevant columns (you can add more features from merged CSVs)
    keep_cols = [
        "SEX_ID", "AGE", "GENRE_NAME", "DISCOUNT_PRICE", 
        "PRICE_RATE", "CATALOG_PRICE", "USABLE_DATE_MON", "USABLE_DATE_TUE",
        "USABLE_DATE_WED", "USABLE_DATE_THU", "USABLE_DATE_FRI", "USABLE_DATE_SAT",
        "USABLE_DATE_SUN", "PURCHASED"
    ]
    # Keep only columns present in the DataFrame
    keep_cols = [c for c in keep_cols if c in train_df.columns]
    train_df = train_df[keep_cols].dropna()

    # Ensure numeric types
    numeric_cols = ["AGE", "DISCOUNT_PRICE", "PRICE_RATE", "CATALOG_PRICE"]
    for col in numeric_cols:
        if col in train_df.columns:
            train_df[col] = pd.to_numeric(train_df[col], errors='coerce')
    train_df = train_df.dropna()

    # Save CSV
    os.makedirs("../data", exist_ok=True)
    train_df.to_csv(OUTPUT_PATH, index=False)

    # -------------------------
    # Info
    # -------------------------
    print("✅ Training dataset saved at", OUTPUT_PATH)
    print("Shape:", train_df.shape)
    print("\nPURCHASED distribution:\n", train_df["PURCHASED"].value_counts())

if __name__ == "__main__":
    build_training_data()
