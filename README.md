# Claims Analytics Portfolio

Healthcare insurance claims analysis using RFM scoring, clustering, and anomaly detection.

## Project Overview

End-to-end analytics pipeline on synthetic health insurance claims data, simulating typical inflation & fraud detection workflows used in insurance actuarial teams.

## Tech Stack

- Python 3.11
- pandas, numpy
- matplotlib
- scikit-learn (upcoming)

## Structure
## Dataset

- 5,000 claims across 800 members and 60 providers
- Date range: 2023-2024
- ICD-10 diagnosis codes across 17 chapters (infectious, neoplasm, circulatory, respiratory, etc.)
- Injected anomalies: 80 high-utilizer members, 10 high-biller providers

## RFM Analysis Results

| Segment    | Members | Percentage |
|------------|---------|------------|
| High Risk  | 193     | 25%        |
| Watch      | 208     | 27%        |
| Moderate   | 215     | 28%        |
| Low Risk   | 152     | 20%        |

High-Risk segment shows roughly 5x higher average monetary value vs Low-Risk, validating the scoring logic for watchlist prioritization.

![RFM Analysis](output/rfm_analysis.png)

## How to Run

```bash
pip install pandas numpy matplotlib
python 01_generate_claims_data.py
python 02_rfm_scoring.py
```

## Roadmap

- [x] Day 1: Data generation + RFM scoring
- [ ] Day 2: K-Means + DBSCAN clustering
- [ ] Day 3-4: Isolation Forest anomaly detection
- [ ] Day 5-6: Medical inflation decomposition
- [ ] Day 7: Provider network analysis

## Author

Baginda Syahputra - Associate Actuary | github.com/Barazan19
