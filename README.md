# Advanced Predictive Customer Lifetime Value (CLV) Engine

This project uses probabilistic Buy-Till-You-Die (BTYD) models to predict future customer activity and project transaction values over a 12-month horizon. It applies K-Means clustering on the predictions to group customers into actionable business segments (Champions, Loyal, At-Risk, Hibernating).

## Setup and Execution

### 1. Requirements
Ensure you have the required Python packages installed in your environment:
```bash
pip install numpy pandas lifetimes scikit-learn fastapi uvicorn
```

### 2. Run the Backend Server
Navigate to the `backend` directory and run:
```bash
python main.py
```
This spins up the FastAPI server on `http://127.0.0.1:8002`. On startup, it automatically generates a realistic `synthetic_transactions.csv` template matching the retail transaction schema.

### 3. Open the Frontend
Visit the server root URL in your browser: `http://127.0.0.1:8002/` to load the interactive dashboard.

---

## Methodology

This engine implements customer lifetime analytics using stochastic transaction models:

1. **RFM Transpose**:
   Raw invoice inputs (Customer, InvoiceDate, total ticket cost) are transformed into:
   - **Frequency (x)**: Number of repeat transactions.
   - **Recency (tx)**: Duration in days between first and last purchase.
   - **Age (T)**: Duration in days between first purchase and end of dataset window.
   - **Monetary Value (m)**: Mean value of repeat transactions.
2. **BG/NBD Probability Model**:
   Models the transaction rate and dropout rate to estimate:
   - Expected transaction counts in a future period.
   - Live probability P(Alive) that the customer is still active.
3. **Gamma-Gamma Monetary Value Model**:
   Estimates expected future transaction value. Validates that monetary value is conditionally independent of purchase frequency.
4. **K-Means Clustering**:
   Normalizes the estimated CLV, P(Alive), Recency, and Frequency metrics to categorize customers into distinct value segments.
