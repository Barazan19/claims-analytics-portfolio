import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

np.random.seed(42)
random.seed(42)

N_CLAIMS = 5000
N_MEMBERS = 800
N_PROVIDERS = 60

start_date = datetime(2023, 1, 1)
end_date = datetime(2024, 12, 31)

diagnosis_pool = [
    ("A09",   "Infectious gastroenteritis"),
    ("A15.0", "Pulmonary tuberculosis"),
    ("B01.9", "Varicella"),
    ("B50.9", "Malaria"),
    ("B24",   "HIV disease"),
    ("C18.9", "Colon cancer"),
    ("C34.1", "Lung cancer"),
    ("C50.9", "Breast cancer"),
    ("C61",   "Prostate cancer"),
    ("D25.9", "Uterine fibroid"),
    ("D50.9", "Iron deficiency anaemia"),
    ("D64.9", "Anaemia unspecified"),
    ("E11.9", "Type 2 diabetes"),
    ("E10.9", "Type 1 diabetes"),
    ("E78.5", "Hyperlipidaemia"),
    ("E66.9", "Obesity"),
    ("E05.9", "Hyperthyroidism"),
    ("F32.9", "Depression"),
    ("F41.1", "Generalised anxiety disorder"),
    ("F10.2", "Alcohol dependence"),
    ("G40.9", "Epilepsy"),
    ("G43.9", "Migraine"),
    ("G20",   "Parkinson disease"),
    ("H26.9", "Cataract"),
    ("H40.9", "Glaucoma"),
    ("H81.1", "Benign paroxysmal vertigo"),
    ("I10",   "Essential hypertension"),
    ("I21.9", "Acute MI"),
    ("I25.1", "Atherosclerotic heart disease"),
    ("I50.9", "Heart failure"),
    ("I63.9", "Cerebral infarction"),
    ("J06.9", "Upper respiratory infection"),
    ("J18.9", "Pneumonia"),
    ("J45.9", "Asthma"),
    ("J44.1", "COPD with exacerbation"),
    ("K21.0", "GERD with oesophagitis"),
    ("K35.9", "Acute appendicitis"),
    ("K80.2", "Gallstone"),
    ("K92.1", "Melaena"),
    ("L02.9", "Skin abscess"),
    ("L40.0", "Psoriasis"),
    ("M54.5", "Low back pain"),
    ("M16.9", "Coxarthrosis"),
    ("M17.9", "Gonarthrosis"),
    ("M79.3", "Panniculitis"),
    ("N18.9", "Chronic kidney disease"),
    ("N39.0", "UTI"),
    ("N40",   "Benign prostatic hyperplasia"),
    ("O80",   "Normal delivery"),
    ("O34.2", "Caesarean delivery"),
    ("S52.5", "Fracture of radius"),
    ("S82.0", "Fracture of patella"),
    ("T14.9", "Injury unspecified"),
    ("Z12.1", "Screening for colorectal cancer"),
    ("Z23",   "Immunisation"),
    ("Z51.1", "Chemotherapy session"),
]

icd10_codes  = [d[0] for d in diagnosis_pool]
icd10_labels = [d[1] for d in diagnosis_pool]

provider_types = ["Hospital", "Clinic", "Specialist", "Lab", "Pharmacy"]

members  = [f"MBR{str(i).zfill(4)}" for i in range(1, N_MEMBERS + 1)]
providers = [f"PRV{str(i).zfill(3)}" for i in range(1, N_PROVIDERS + 1)]
provider_type_map = {p: random.choice(provider_types) for p in providers}

high_utilizer_members = random.sample(members, 80)
high_biller_providers = random.sample(providers, 10)

def random_date(start, end):
    delta = end - start
    return start + timedelta(days=random.randint(0, delta.days))

rows = []
for i in range(N_CLAIMS):
    member = random.choices(
        members,
        weights=[5 if m in high_utilizer_members else 1 for m in members]
    )[0]
    provider = random.choices(
        providers,
        weights=[4 if p in high_biller_providers else 1 for p in providers]
    )[0]
    claim_date = random_date(start_date, end_date)

    base_amount = np.random.lognormal(mean=7.5, sigma=1.2)
    if provider in high_biller_providers:
        base_amount *= np.random.uniform(2.0, 5.0)

    dx_idx = random.randrange(len(icd10_codes))

    rows.append({
        "claim_id":        f"CLM{str(i+1).zfill(5)}",
        "member_id":       member,
        "provider_id":     provider,
        "provider_type":   provider_type_map[provider],
        "claim_date":      claim_date.strftime("%Y-%m-%d"),
        "diagnosis_code":  icd10_codes[dx_idx],
        "diagnosis_label": icd10_labels[dx_idx],
        "claim_amount":    round(base_amount, 2),
        "approved_amount": round(base_amount * np.random.uniform(0.7, 1.0), 2),
        "status":          random.choices(
                               ["Approved", "Rejected", "Pending"],
                               weights=[80, 10, 10]
                           )[0],
    })

df = pd.DataFrame(rows)

os.makedirs("data", exist_ok=True)
df.to_csv("data/claims_raw.csv", index=False)

print(f"Generated {len(df)} claims")
print(f"Date range  : {df['claim_date'].min()} to {df['claim_date'].max()}")
print(f"Total amount: {df['claim_amount'].sum():,.2f}")
print(f"\nDiagnosis distribution (top 10):")
print(df.groupby(["diagnosis_code", "diagnosis_label"])
        .size()
        .sort_values(ascending=False)
        .head(10)
        .to_string())
print(f"\nSample rows:")
print(df.head(3).to_string())