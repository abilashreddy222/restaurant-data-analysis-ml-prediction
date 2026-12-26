# Restaurant Data Analysis & Rating Prediction

**Live Web App:** https://restaurant-data-analysis-ml-prediction.onrender.com

An interactive web platform built with **Flask, Plotly, Scikit-learn, and SQLite** that turns a dataset of **9,551 real restaurants** into visual insights and machine learning rating estimates.

---

## 1. Purpose of the Project
Raw restaurant spreadsheets are hard to read and analyze. This project transforms the original academic data science notebook into a clean, browser-based application so anyone — restaurant owners, analysts, or non-technical visitors — can:
- Explore restaurant trends across **141 cities**, **146 cuisines**, and **4 price tiers**.
- Search, filter, and export restaurant records to **CSV** or **Excel**.
- Estimate a restaurant's rating (out of **5.0**) using pre-trained Machine Learning models and see *why* the model predicted that score.

---

## 2. Why It Is Used & Key Advantages
- **No Code Required:** Users interact with charts, filters, and forms in a web browser instead of running notebook cells.
- **Fast & Efficient:** Analytics are cached in memory for instant loading, and ML models are trained offline once and loaded from `.joblib` files rather than retraining on every request.
- **Honest, Leak-Free ML:** Removes `Restaurant ID` and target-derived columns (`Rating color`, `Rating text`) and fits all preprocessing strictly on training data.
- **Responsive & Accessible:** Works on desktop and mobile with a **Dark / Light Mode** toggle.
- **Hosting-Ready:** Includes production WSGI entry points (`wsgi.py`, `Procfile`), `/healthz` health check, security headers, and a cookie/privacy notice.

---

## 3. Project Architecture

```text
Browser (HTML + CSS + Plotly.js)
   │  HTTP requests / AJAX JSON (/api/predict)
   ▼
app.py  (Flask routes, input validation, security headers, CSV/XLSX exports)
   ├──► backend/data_loader.py    ──► Loads & cleans Dataset .csv once into memory
   ├──► backend/analytics.py      ──► Computes KPIs, charts & filters (cached)
   ├──► backend/ml_pipeline.py    ──► Runs inference using saved models/*.joblib
   ├──► backend/explainability.py ──► Calculates per-feature +/- impact on predictions
   ├──► backend/database.py       ──► Saves/reads prediction history in SQLite
   └──► backend/exports.py        ──► Builds filtered CSV and Excel downloads
```

### Folder Structure
```text
├── app.py                                  # Main Flask web application
├── config.py                               # Environment & security configuration
├── wsgi.py                                 # Production WSGI entry point
├── Procfile                                # Cloud start command (Gunicorn)
├── requirements.txt                        # Python dependencies
├── backend/
│   ├── data_loader.py                      # CSV loading & cleaning
│   ├── analytics.py                        # Dynamic KPIs & chart aggregations
│   ├── ml_pipeline.py                      # Preprocessing + ML inference
│   ├── explainability.py                   # Local prediction explanations
│   ├── database.py                         # Parameterized SQLite queries
│   └── exports.py                          # CSV & Excel export helpers
├── frontend/
│   ├── templates/                          # Responsive HTML pages
│   └── static/                             # CSS theme & Plotly JS helpers
├── models/
│   ├── train_models.py                     # Offline model training & evaluation script
│   ├── metadata.json                       # Verified R², MAE, RMSE & CV metrics
│   └── *.joblib                            # Saved Scikit-learn Pipelines
├── tests/                                  # 24 automated Pytest checks
└── VANAM_ABILASH_REDDY_Internship_Level1_2_3_Tasks123/
    ├── Dataset .csv                        # Original dataset (preserved)
    ├── internship level1,2,3task123.ipynb  # Original notebook (preserved)
    └── internship level1,2,3task123.html   # Original HTML export (preserved)
```

---

## 4. Dataset Audit & Verified Machine Learning Results
- **Dataset Size:** 9,551 restaurants, 21 columns, 0 duplicate rows, 9 missing values in `Cuisines`.
- **Key Data Finding:** **2,148** restaurants have an `Aggregate rating` of `0.0` (`Not rated`) because they have **3 or fewer votes**. All **7,403** rated restaurants have **4 or more votes** and ratings between `1.8` and `4.9`.
- **Original vs. Verified Evaluation (`random_state=42`, 80/20 split, 5-fold CV):**
  - The original README reported approximate R² scores of **~0.39** (Linear Regression), **~0.93** (Decision Tree), and **~0.97** (Random Forest).
  - Our leak-free re-evaluation confirms why:

| Scenario | Linear Regression (R²) | Decision Tree (R²) | Random Forest (R²) | Gradient Boosting (R²) |
| --- | --- | --- | --- | --- |
| **Full Dataset (9,551 rows, incl. `0.0`)** | 0.3798 | 0.9524 | **0.9627** (`RMSE 0.2912`, `MAE 0.1914`) | 0.9608 |
| **Rated Restaurants Only (7,403 rows, with Votes)** | 0.5225 | 0.5523 | **0.6508** (`RMSE 0.3286`, `MAE 0.2436`) | 0.6424 |
| **Pre-Launch (7,403 rows, no Votes)** | 0.4790 | 0.4550 | **0.5469** (`RMSE 0.3744`, `MAE 0.2895`) | 0.5220 |

---

## 5. Main Web Application Features
- **Dashboard Overview (`/`):** 4 key metrics + 4 interactive charts with links to deep-dive pages.
- **Search Restaurants (`/explorer`):** Multi-filter search, sorting, pagination, and filtered CSV/Excel export.
- **Cities & Map (`/geographic`):** Country, city, and neighborhood rankings with an interactive coordinate map.
- **Popular Cuisines (`/cuisines`):** Multi-cuisine analysis without double-counting unique restaurants.
- **Ratings & Votes (`/ratings`) & Prices & Value (`/pricing`):** Rating distributions, vote correlations, price tiers, and high-rated affordable spots.
- **Predict a Rating (`/predict`):** Instant no-reload AJAX rating estimation, local currency hints, feature-impact breakdown, and SQLite history.
- **Model Accuracy (`/performance`):** Scenario comparison, 5-fold CV scores, permutation importance, and error plots.
- **Info & Legal Pages:** `/about`, `/privacy`, `/cookies`, `/terms`, and `/healthz`.

---

## 6. How to Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Retrain ML models and regenerate models/metadata.json
python models/train_models.py

# 3. Run automated tests
pytest -v

# 4. Start the web app
python app.py
```
Open `http://127.0.0.1:5000/` in your browser.

---

## 7. Limitations
- 90.6% of records are in India, and `Average Cost for two` is stored in 12 local currencies without currency conversion.
- Rating predictions are statistical estimates from historical listings and do not guarantee future restaurant performance.
