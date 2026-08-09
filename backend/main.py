import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
import pandas as pd
import numpy as np
import io
import os
from datetime import datetime, timedelta

from clv_models import prepare_rfm_data, fit_clv_models
from segmentation import segment_customers

app = FastAPI(title="Advanced Predictive Customer Lifetime Value Engine Backend")

# Serve frontend static assets directly from root
FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))

@app.get("/", response_class=HTMLResponse)
def read_root():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        return f.read()

@app.get("/style.css")
def read_style():
    return FileResponse(os.path.join(FRONTEND_DIR, "style.css"))

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global path for sample data file
SAMPLE_FILE_PATH = os.path.join(os.path.dirname(__file__), "synthetic_transactions.csv")

def create_synthetic_transactions():
    """
    Generates a realistic synthetic transaction log matching the UCI Online Retail schema.
    """
    print("Creating synthetic transaction CSV...")
    np.random.seed(42)
    
    num_customers = 300
    customer_ids = [f"CUST{1000 + i}" for i in range(num_customers)]
    
    # Target date range: 2024-01-01 to 2024-12-31
    start_date = datetime(2024, 1, 1)
    
    # Store rows
    data = []
    
    # Each customer gets random activity parameters
    for cust_id in customer_ids:
        # P(Alive) dropout probability
        dropout_prob = np.random.beta(2, 8)
        # Average purchase frequency rate (purchases per month)
        monthly_rate = np.random.gamma(2, 0.5)
        # Average spend per transaction
        avg_spend = np.random.lognormal(3.5, 0.6) # Median around $33
        
        # When did the customer first purchase?
        first_purchase_offset = np.random.randint(0, 200) # first purchase within first 200 days
        first_date = start_date + timedelta(days=first_purchase_offset)
        
        # Did the customer churn early?
        active_days = 365 - first_purchase_offset
        if np.random.random() < dropout_prob:
            # Dropped out early
            active_days = int(active_days * np.random.uniform(0.1, 0.8))
            
        last_date = first_date + timedelta(days=active_days)
        
        # Generate transactions
        curr_date = first_date
        invoice_num = 500000
        
        # First transaction
        qty = np.random.randint(1, 10)
        unit_price = float(round(avg_spend / qty, 2))
        if unit_price <= 0: unit_price = 0.99
        data.append([
            f"INV{invoice_num}", "MOCK85123", "Mock Product A", qty, 
            curr_date.strftime("%Y-%m-%d %H:%M"), unit_price, cust_id, "United Kingdom"
        ])
        invoice_num += 1
        
        # Repeat transactions
        num_repeats = int(monthly_rate * (active_days / 30.0))
        if num_repeats > 0:
            intervals = np.random.exponential(active_days / num_repeats, num_repeats)
            for interval in intervals:
                curr_date += timedelta(days=int(interval))
                if curr_date > last_date or curr_date > datetime(2024, 12, 31):
                    break
                qty = np.random.randint(1, 10)
                unit_price = float(round(avg_spend / qty, 2))
                if unit_price <= 0: unit_price = 0.99
                data.append([
                    f"INV{invoice_num}", "MOCK85123", "Mock Product A", qty, 
                    curr_date.strftime("%Y-%m-%d %H:%M"), unit_price, cust_id, "United Kingdom"
                ])
                invoice_num += 1

    df = pd.DataFrame(data, columns=[
        "InvoiceNo", "StockCode", "Description", "Quantity", 
        "InvoiceDate", "UnitPrice", "CustomerID", "Country"
    ])
    
    df.to_csv(SAMPLE_FILE_PATH, index=False)
    print(f"Synthetic transactions file generated successfully at {SAMPLE_FILE_PATH}. Shape: {df.shape}")

# Generate sample transactions file on startup if not present
if not os.path.exists(SAMPLE_FILE_PATH):
    create_synthetic_transactions()

@app.get("/api/download_sample")
def download_sample():
    if not os.path.exists(SAMPLE_FILE_PATH):
        create_synthetic_transactions()
    return FileResponse(SAMPLE_FILE_PATH, media_type="text/csv", filename="sample_transactions.csv")

@app.post("/api/upload")
async def upload_transactions(file: UploadFile = File(...)):
    try:
        # Read uploaded CSV
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        
        # Verify required columns exist
        required_cols = ["CustomerID", "InvoiceDate", "Quantity", "UnitPrice"]
        missing_cols = [c for c in required_cols if c not in df.columns]
        if missing_cols:
            raise HTTPException(
                status_code=400, 
                detail=f"Uploaded CSV is missing required columns: {missing_cols}. Please download the template."
            )
            
        # 1. Prepare RFM data
        rfm, max_date = prepare_rfm_data(df)
        
        if rfm.empty:
            raise HTTPException(status_code=400, detail="Prepared dataset is empty after filtering nulls and negative returns.")
            
        # 2. Fit BG/NBD and Gamma-Gamma
        bgf, ggf, results = fit_clv_models(rfm)
        
        # 3. Apply Segmentation
        segmented_results = segment_customers(results)
        
        # 4. Calculate Cohort Summary
        summary_stats = {
            "total_customers": int(len(segmented_results)),
            "repeat_customers": int((segmented_results["frequency"] > 0).sum()),
            "total_revenue": float((df["Quantity"] * df["UnitPrice"]).sum()),
            "max_date": max_date.strftime("%Y-%m-%d"),
            "average_clv": float(segmented_results["clv_12m"].mean())
        }
        
        # 5. Segment breakdown details
        segment_breakdown = []
        for segment_name, group in segmented_results.groupby("segment"):
            segment_breakdown.append({
                "segment": segment_name,
                "count": int(len(group)),
                "pct": float(len(group) / len(segmented_results)),
                "mean_clv": float(group["clv_12m"].mean()),
                "mean_frequency": float(group["frequency"].mean()),
                "mean_recency": float(group["recency"].mean()),
                "mean_p_alive": float(group["p_alive"].mean())
            })
            
        # 6. Customer details for dashboard table (top 100 sorted by CLV)
        top_customers = segmented_results.sort_values(by="clv_12m", ascending=False).head(100)
        customer_list = []
        for cust_id, row in top_customers.iterrows():
            customer_list.append({
                "customer_id": str(cust_id),
                "frequency": int(row["frequency"]),
                "recency": float(row["recency"]),
                "T": float(row["T"]),
                "monetary_value": float(row["monetary_value"]),
                "p_alive": float(row["p_alive"]),
                "expected_transactions": float(row["predicted_purchases_12m"]),
                "expected_monetary_value": float(row["expected_monetary_value"]),
                "clv_12m": float(row["clv_12m"]),
                "segment": str(row["segment"])
            })
            
        # 7. Generate model heatmap data: expected transactions based on Frequency & Recency grid
        # Create a grid for P(Alive) heatmap
        max_freq = min(int(segmented_results["frequency"].max()), 30)
        if max_freq < 5: max_freq = 10
        max_rec = int(segmented_results["T"].max())
        
        freq_axis = list(range(0, max_freq + 1))
        rec_axis = list(np.linspace(0, max_rec, 20))
        
        # Expected purchases or P(Alive) grid
        z_palive = []
        for freq in freq_axis:
            row_p = []
            for rec in rec_axis:
                # We calculate P(Alive) for each cell
                # If recency is greater than T (not possible in practice, but we evaluate recency <= T)
                # We assume T is the max observed period end
                p = bgf.conditional_probability_alive(
                    np.array([freq]), np.array([rec]), np.array([max_rec])
                )[0]
                row_p.append(float(p))
            z_palive.append(row_p)
            
        heatmap_data = {
            "x_recency": [float(r) for r in rec_axis],
            "y_frequency": freq_axis,
            "z_palive": z_palive
        }
        
        # 8. Scatter plot data (subset of max 500 customers for fast loading)
        scatter_subset = segmented_results.sample(min(len(segmented_results), 500), random_state=42)
        scatter_data = []
        for cust_id, row in scatter_subset.iterrows():
            scatter_data.append({
                "x_clv": float(row["clv_12m"]),
                "y_palive": float(row["p_alive"]),
                "frequency": int(row["frequency"]),
                "segment": str(row["segment"])
            })
            
        return {
            "summary_stats": summary_stats,
            "segment_breakdown": segment_breakdown,
            "customers": customer_list,
            "heatmap": heatmap_data,
            "scatter": scatter_data
        }
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Failed to process CSV: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8002)
