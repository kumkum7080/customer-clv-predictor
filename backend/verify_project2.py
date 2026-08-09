import pandas as pd
import numpy as np
from clv_models import prepare_rfm_data, fit_clv_models
from segmentation import segment_customers
from datetime import datetime, timedelta

def generate_test_transactions(num_customers=100):
    np.random.seed(42)
    start_date = datetime(2024, 1, 1)
    data = []
    
    for i in range(num_customers):
        cust_id = f"CUST{1000 + i}"
        # Some are high value loyal, some churned, some low value
        is_loyal = i % 3 == 0
        is_one_time = i % 5 == 0
        
        # Initial purchase
        first_date = start_date + timedelta(days=np.random.randint(0, 180))
        data.append(["INV_INIT", "ITEM", 1, first_date, 50.0, cust_id])
        
        if is_one_time:
            continue
            
        # Subsequent repeat purchases
        num_repeats = np.random.randint(2, 8) if is_loyal else np.random.randint(1, 3)
        curr_date = first_date
        for r in range(num_repeats):
            curr_date += timedelta(days=np.random.randint(15, 60))
            if curr_date > datetime(2024, 12, 31):
                break
            data.append([f"INV_{cust_id}_{r}", "ITEM", 1, curr_date, 50.0, cust_id])
            
    df = pd.DataFrame(data, columns=["InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID"])
    df['TotalAmount'] = df['Quantity'] * df['UnitPrice']
    return df

def test_project2():
    print("=== Testing Project 2 Calculations ===")
    
    # 1. Generate test transactions (100 customers)
    df = generate_test_transactions(100)
    print(f"Input transactions shape: {df.shape}")
    
    # 2. Test RFM Preparation
    rfm, max_date = prepare_rfm_data(df)
    assert len(rfm) == 100, f"Expected 100 customers, got {len(rfm)}"
    print("1. RFM Preprocessing: SUCCESS")
    
    # 3. Test BG/NBD and Gamma-Gamma model training
    # Use a penalizer of 0.1 to guarantee convergence on small datasets
    bgf, ggf, results = fit_clv_models(rfm)
    assert 'p_alive' in results.columns, "Missing P(Alive) column"
    assert 'clv_12m' in results.columns, "Missing CLV column"
    
    # Check that high frequency has higher CLV
    avg_clv_loyal = results.loc[results['frequency'] >= 3, 'clv_12m'].mean()
    avg_clv_inactive = results.loc[results['frequency'] == 0, 'clv_12m'].mean()
    
    print(f"Loyal customers avg CLV: ${avg_clv_loyal:.2f}")
    print(f"One-time customers avg CLV: ${avg_clv_inactive:.2f}")
    assert avg_clv_loyal > avg_clv_inactive, "Loyal customers should have higher CLV than one-time customers"
    print("2. BTYD Fitting & Estimation: SUCCESS")
    
    # 4. Test Customer Segmentation
    segmented = segment_customers(results, num_clusters=4)
    assert 'segment' in segmented.columns, "Missing segment label"
    assert len(segmented['segment'].unique()) == 4, "Expected 4 segments"
    print("3. Segmentation K-Means: SUCCESS")
    
    print("=== All tests for Project 2 passed successfully! ===")

if __name__ == "__main__":
    test_project2()
