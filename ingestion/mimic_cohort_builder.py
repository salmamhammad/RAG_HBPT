import pandas as pd
from google.cloud import bigquery

client = bigquery.Client()

def build_mimic_cohort(output_path="data/documents/datasets/mimic_cohort.csv"):
    print("Extracting MIMIC-IV Cohort...")
    # 1. Base ICU stays
    icu = client.query("""
        SELECT ie.subject_id, ie.hadm_id, ie.stay_id, ie.intime, ie.outtime,
               p.gender, p.anchor_age AS age
        FROM `physionet-data.mimiciv_icu.icustays` ie
        JOIN `physionet-data.mimiciv_hosp.patients` p ON ie.subject_id = p.subject_id
    """).to_dataframe()

    # 2. Treatment (Vasopressor within 24h)
    vaso = client.query("""
        SELECT ie.stay_id, MIN(ie.starttime) AS vaso_start
        FROM `physionet-data.mimiciv_icu.inputevents` ie
        JOIN `physionet-data.mimiciv_icu.d_items` di ON ie.itemid = di.itemid
        WHERE LOWER(di.label) LIKE '%norepinephrine%' OR LOWER(di.label) LIKE '%vasopressin%'
        GROUP BY ie.stay_id
    """).to_dataframe()

    icu = icu.merge(vaso, on="stay_id", how="left")
    icu["z"] = ((icu["vaso_start"].notna()) & (icu["vaso_start"] - icu["intime"] <= pd.Timedelta(hours=24))).astype(int)

    # 3. Outcome (28-day mortality)
    adm = client.query("SELECT hadm_id, deathtime FROM `physionet-data.mimiciv_hosp.admissions`").to_dataframe()
    icu = icu.merge(adm, on="hadm_id", how="left")
    icu["Y"] = ((icu["deathtime"].notna()) & (icu["deathtime"] - icu["intime"] <= pd.Timedelta(days=28))).astype(int)

    # 4. Covariates (Labs)
    labs = client.query("""
        SELECT le.hadm_id,
               MAX(CASE WHEN le.itemid = 50912 THEN le.valuenum END) AS creatinine,
               MAX(CASE WHEN le.itemid = 51301 THEN le.valuenum END) AS wbc
        FROM `physionet-data.mimiciv_hosp.labevents` le GROUP BY le.hadm_id
    """).to_dataframe()
    icu = icu.merge(labs, on="hadm_id", how="left")

    icu = icu.dropna(subset=["z", "Y", "age", "creatinine"])
    icu.to_csv(output_path, index=False)
    print(f"Saved {len(icu)} rows to {output_path}")

if __name__ == "__main__":
    build_mimic_cohort()