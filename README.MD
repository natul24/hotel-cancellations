# Hotel Cancellation Intelligence
**Revenue Risk System**

A machine learning pipeline that predicts hotel booking cancellations and quantifies revenue at risk. This project uses XGBoost to identify high-risk bookings, tracks key cancellation drivers (length of stay, lead time, special requests), and provides an interactive Streamlit dashboard for portfolio-level insights and individual booking scoring. For this assignment, we intentionally went beyond the core modeling scope by applying engineering and deployment practices from other subjects: moving from notebook-based experimentation to a modular, reproducible pipeline and deploying an end-user interface with Streamlit.

---

## Project Structure

This repository includes both a legacy notebook-first workflow and a modular production-style pipeline. `notebooks/Hotel_Cancellation_Legacy.ipynb` captures the original end-to-end experimentation flow, while `src/` contains the refactored implementation used for reproducible training (`src/main.py`) and integration with the Streamlit app (`app.py`).


```
hotel_cancellation/
│
├── src/      
│   ├── data_load.py   
│   ├── data_clean.py     
│   ├── feature_engineering.py 
│   ├── training.py            
│   ├── evaluation.py   
│   └── main.py 
│
├── data/                
│   ├── hotel_bookings.csv          
│   └── test_predictions.csv    
│
├── model/                                  # Trained model artifacts
│   └── xgb_model.joblib  
│
├── notebooks/    
│   ├── Hotel_Cancellation_Legacy.ipynb     # Rapid model experimentation
│   └── Hotel_Cancellation_Modular.ipynb    # Refactored modular pipeline
│
├── artifacts/                              # Additional outputs
│
├── app.py                                  # Streamlit interface  
├── environment.yml           
└── README.md              
```

---

## How to Run

### Environment Setup

### Conda (`environment.yml`)
```powershell
conda env create -f environment.yml
conda activate hotel_cancellation
```

> **macOS note:** Some Mac users may hit dependency/runtime issues when running the pipeline (especially around compiled scientific packages). If that happens, install OpenMP support and retry:
```powershell
conda install -c conda-forge llvm-openmp
```


### Run Pipeline and App
#### Step 1: Train the model
```bash
python src/main.py
```
This runs the full pipeline and saves two artifact files:
- `model/xgb_model.joblib` - the trained XGBoost model + feature names
- `data/test_predictions.csv` - test set predictions for the portfolio dashboard

#### Step 2: Launch the Streamlit app
```bash
streamlit run app.py
```
The app reads the two artifact files produced above.

---

## Module Responsibilities

| File | Responsibility |
|------|---------------|
| `src/data_load.py` | Load `data/hotel_bookings.csv`; download from Kaggle if missing |
| `src/data_clean.py` | Drop leakage columns (`reservation_status`, etc.); fill nulls |
| `src/feature_engineering.py` | Add `total_stay`, `revenue_at_risk`, `commitment_score`; label-encode; split |
| `src/training.py` | GridSearchCV for Decision Tree, Random Forest, XGBoost |
| `src/evaluation.py` | All plots - importances, ROC, confusion matrix, SHAP, revenue risk matrix |
| `src/main.py` | Orchestrates all steps; saves artifacts to `model/` and `data/` |
| `app.py` | Streamlit dashboard - Booking Scorer + Portfolio Dashboard |