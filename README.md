# 🦉 Zippto Night Owl — Night Delivery Business Analysis Dashboard

An interactive, portfolio-ready business analytics dashboard built with **Python, Streamlit, Plotly, Pandas, and NumPy** to evaluate Zippto's night delivery launch (`00:00–04:00 IST`) and its randomized **Free Delivery Experiment**.

---

## Project Structure (Streamlit Community Cloud Ready)

```text
ZIPPTO_NIGHT_OWL PROJECT/
├── app.py                   # Main 3-page Streamlit + Plotly dashboard
├── data_processing.py       # Automated data cleaning, auditing, cost modeling & KPIs
├── requirements.txt         # Python dependencies
├── README.md                # Setup, methodology & cloud deployment guide
├── .gitignore               # Git ignore rules
├── .streamlit/
│   └── config.toml          # Dark navy & purple UI theme configuration
└── data/                    # Required CSV & JSON dataset files (~39.4 MB total)
    ├── orders.csv
    ├── customers.csv
    ├── stores.csv
    ├── riders.csv
    ├── experiment_assignment.csv
    ├── cost_rider_by_hour.csv
    └── cost_sheet.json
```

All dataset reads use clean **relative paths** (e.g., `data/orders.csv`, `data/cost_sheet.json`) with automatic fallback to the module directory so the app works reliably locally and on Streamlit Community Cloud.

---

## Run Locally

```powershell
cd "c:\Users\harsh\Downloads\ZIPPTO_NIGHT_OWL PROJECT"
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

Open **http://localhost:8501** in your browser.

To verify all 12 business question calculations in the CLI:
```powershell
py data_processing.py
```

---

## Deploy on Streamlit Community Cloud

1. **Create a GitHub repository** (public or private) — e.g., `zippto-night-owl-dashboard`.
2. **Push this entire folder** to the root of that GitHub repository:
   ```powershell
   cd "c:\Users\harsh\Downloads\ZIPPTO_NIGHT_OWL PROJECT"
   git init
   git add .
   git commit -m "Initial commit: Zippto Night Owl Streamlit dashboard"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```
   > **Note on file sizes:** `data/orders.csv` is ~36.9 MB (under GitHub's 50 MB warning and 100 MB hard limit), so it pushes directly via standard Git without needing Git LFS.
3. Go to **[https://share.streamlit.io](https://share.streamlit.io)** and sign in with GitHub.
4. Click **Create app** → select your repository, branch `main`, and main file path `app.py`.
5. Click **Deploy** — Streamlit Cloud installs `requirements.txt`, applies `.streamlit/config.toml`, loads `data/*`, and publishes your live URL!

---

## Dashboard Pages

### 1. Business Overview
- Total **Delivered Orders**, **Net GMV** (Gross GMV minus refunds), **Average Order Value (AOV)**, **Active Customers**, and **Night Order Share (%)**.
- Interactive **City-wise distribution** (toggle between Delivered Orders, Net GMV, and Gross GMV).
- **Order Status Distribution** donut chart (`DELIVERED`, `REFUNDED`, `CANCELLED`).
- **Weekly** (stacked Day vs Night) and **Daily** order trends with a launch marker on **Sep 28, 2026**.
- Ranked city performance table with CSV export and expandable **Data Quality & Cleaning Audit** funnel (`340,249 → 316,981`).

### 2. Night Operations & Profitability
- **Day vs Night** KPIs and comparative charts: Orders, Average GMV, On-Time Delivery %, Refund Rate %, and Contribution Margin per order.
- **City-wise Night Orders** and diverging **Night Contribution Margin per Order** chart (including fixed cost of **₹2,300 / night-enabled store / night** across all **56 launch nights**, including zero-order store-nights).
- **Night Unit Economics Waterfall** showing gross margin → delivery fee → rider cost (`₹58/order`) → packaging (`₹7/order`) → fixed store cost → net contribution margin.
- **Night Repeat Customer Rate** (`2+` night orders among night buyers).
- **24-Hour Hourly Delivery Performance** (Orders, On-Time %, Rider Cost, and Variable Contribution from 00:00–23:59 IST).

### 3. Free Delivery Experiment
- **Free Delivery vs Control** summary KPIs: Assigned Users, Night Orders per User, Relative Lift %, Night Conversion Rate %, and Avg Variable Contribution per Night Order (before fixed store cost).
- **Statistical validation** using Welch's two-sample test (`t`-statistic, `p`-value, 95% confidence interval) and city-level randomization balance check.
- **Weekly Experiment Performance & Lift Trajectory** highlighting **novelty decay** from Week 1 (`+36.6%` lift) down to Week 8 (`~0%` lift).
- Group comparison bar charts, city-level breakdown, downloadable weekly CSV table, and data-backed recommendation.

---

## Verified Key Findings

| Metric | Verified Value |
|---|---|
| Raw order rows | 340,249 |
| Duplicate rows removed (Q10) | 3,702 (1,133 exact + 2,569 duplicate `order_id`, preferring `app`) |
| Test orders removed | 900 |
| Raw UTC timestamps converted to IST (Q11) | 102,224 |
| City spellings standardized | 13 raw variants → 4 canonical cities |
| Delivered orders across 16 weeks (Q1) | **316,981** |
| Refund rows matched to original orders | **10,005 / 10,005** (0 unmatched) |
| Night order share since launch (Q3) | **16.89%** (29,343 of 173,726) |
| AOV — Night vs Day (Q4) | **₹475.08** vs **₹575.30** |
| On-Time % — Night vs Day (Q5) | **80.31%** vs **66.58%** |
| Contribution Margin/order — Night vs Day (Q6) | **-₹21.52** vs **+₹97.17** |
| Most negative night margin city (Q7) | **Hyderabad (-₹52.14/order)**, followed by Gurugram (-₹50.65) |
| Night repeat customer rate (Q8) | **85.72%** (7,687 / 8,968 customers) |
| Refund rate — Night vs Day (Q9) | **2.72%** vs **1.81%** |
| Experiment lift — Free Delivery vs Control (Q12) | **+14.85%** overall (0.7467 vs 0.6501 orders/user, `p < 0.0001`), decaying to **0%** by Week 8 |
