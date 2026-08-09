import numpy as np
import pandas as pd
from lifetimes import BetaGeoFitter, GammaGammaFitter
from lifetimes.utils import summary_data_from_transaction_data

def prepare_rfm_data(df, customer_id_col='CustomerID', datetime_col='InvoiceDate', monetary_value_col='UnitPrice', quantity_col='Quantity'):
    """
    Cleans raw transaction logs and transforms them into (frequency, recency, T, monetary_value) matrix.
    Also handles total transaction value calculation: TotalAmount = Quantity * UnitPrice
    """
    # 1. Clean transactions
    df_clean = df.copy()
    
    # Standardize column names/types
    df_clean[customer_id_col] = df_clean[customer_id_col].astype(str).str.split('.').str[0]
    df_clean = df_clean[df_clean[customer_id_col] != 'nan']
    df_clean = df_clean[df_clean[customer_id_col] != '']
    
    # Parse date
    df_clean[datetime_col] = pd.to_datetime(df_clean[datetime_col])
    
    # Calculate Total Spend for each row if not already present
    if 'TotalAmount' not in df_clean.columns:
        df_clean['TotalAmount'] = df_clean[quantity_col] * df_clean[monetary_value_col]
        
    # Remove negative returns or zero price items (standard UCI Retail cleaning step)
    df_clean = df_clean[(df_clean['Quantity'] > 0) & (df_clean['TotalAmount'] > 0)]
    
    # 2. Compute RFM summary data
    # observation_period_end is the maximum date in the dataset
    end_date = df_clean[datetime_col].max()
    
    rfm = summary_data_from_transaction_data(
        df_clean,
        customer_id_col=customer_id_col,
        datetime_col=datetime_col,
        monetary_value_col='TotalAmount',
        observation_period_end=end_date
    )
    
    return rfm, end_date

def fit_clv_models(rfm, monthly_discount_rate=0.01):
    """
    Fits BG/NBD and Gamma-Gamma models using the lifetimes library.
    Returns the fitted models, predicted P(Alive), 12-month expected transactions, 
    expected monetary value, and 12-month predictive CLV.
    """
    # Fit BG/NBD model
    bgf = BetaGeoFitter(penalizer_coef=0.01)
    bgf.fit(rfm['frequency'], rfm['recency'], rfm['T'])
    
    # Calculate conditional probability of being alive
    p_alive = bgf.conditional_probability_alive(
        rfm['frequency'], rfm['recency'], rfm['T']
    )
    
    # Predict transactions for the next 12 months (365 days / 30 = ~12 periods or 365 days)
    # lifetimes accepts time in units of T (days)
    predicted_purchases_12m = bgf.conditional_expected_number_of_purchases_up_to_time(
        365, rfm['frequency'], rfm['recency'], rfm['T']
    )
    
    # Fit Gamma-Gamma model (only on customers with repeat purchases)
    # Select customers who made at least one repeat purchase
    returning_customers = rfm[rfm['frequency'] > 0]
    
    ggf = GammaGammaFitter(penalizer_coef=0.01)
    ggf.fit(returning_customers['frequency'], returning_customers['monetary_value'])
    
    # Estimate expected average transaction value (monetary value)
    # For repeat customers, we use Gamma-Gamma. For non-repeat, we can use their historical value or population mean.
    expected_monetary_value = ggf.conditional_expected_average_profit(
        rfm['frequency'], rfm['monetary_value']
    )
    
    # Predict CLV for the next 12 months
    # lifetimes customer_lifetime_value expects time in MONTHS if discount rate is monthly
    clv_12m = ggf.customer_lifetime_value(
        bgf,
        rfm['frequency'],
        rfm['recency'],
        rfm['T'],
        rfm['monetary_value'],
        time=12, # 12 months
        discount_rate=monthly_discount_rate
    )
    
    # Assemble results
    results_df = rfm.copy()
    results_df['p_alive'] = p_alive
    results_df['predicted_purchases_12m'] = predicted_purchases_12m
    results_df['expected_monetary_value'] = expected_monetary_value
    results_df['clv_12m'] = clv_12m
    
    return bgf, ggf, results_df
