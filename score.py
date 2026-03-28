"""
Scoring Script — High-Value Customer Prediction
=================================================
Author: Ahmed El Abed (60301047)
Course: DSAI 4103 — Business Analytics

This script loads the trained model and predicts whether a customer
is high-value based on their behavioral purchasing metrics.

Usage:
    python score.py

    Or import in another script:
        from score import predict_customer
        result = predict_customer(
            recency=10, frequency=25, avg_quantity=8,
            avg_price=4.5, unique_products=80, total_items=1500
        )
"""

import joblib
import pandas as pd


def predict_customer(recency, frequency, avg_quantity, avg_price,
                     unique_products, total_items, country_uk=1):
    """
    Predict whether a customer is high-value based on behavioral metrics.

    Parameters:
        recency (int): Days since last purchase
        frequency (int): Number of distinct orders
        avg_quantity (float): Average items per transaction line
        avg_price (float): Average unit price of items purchased
        unique_products (int): Number of distinct products purchased
        total_items (int): Total quantity of items purchased
        country_uk (int): 1 if UK customer, 0 otherwise

    Returns:
        dict: prediction (0 or 1), label, and probability
    """
    # Load the saved model
    model = joblib.load("customer_value_model.pkl")

    # Derive computed features
    avg_items_per_order = total_items / frequency if frequency > 0 else 0
    price_range = avg_price * 2  # Approximate; in production use actual max-min

    # Build feature vector matching training columns
    features = pd.DataFrame([[
        recency, frequency, avg_quantity, avg_price,
        unique_products, total_items, avg_items_per_order,
        price_range, country_uk
    ]], columns=[
        'Recency', 'Frequency', 'AvgQuantity', 'AvgPrice',
        'UniqueProducts', 'TotalItems', 'AvgItemsPerOrder',
        'PriceRange', 'Country_UK'
    ])

    # Predict
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1]

    return {
        'prediction': int(prediction),
        'label': 'High-Value' if prediction == 1 else 'Not High-Value',
        'probability': round(float(probability), 4)
    }


# ---- Main: Demo usage ----
if __name__ == "__main__":
    print("=" * 50)
    print("High-Value Customer Prediction — Scoring Script")
    print("=" * 50)

    # Example 1: Frequent UK buyer
    result = predict_customer(
        recency=5, frequency=50, avg_quantity=10, avg_price=5.0,
        unique_products=120, total_items=3000, country_uk=1
    )
    print(f"\nCustomer 1 (Frequent, Diverse, UK):")
    print(f"  Prediction: {result['label']}")
    print(f"  Probability: {result['probability']:.2%}")

    # Example 2: Inactive international customer
    result = predict_customer(
        recency=400, frequency=1, avg_quantity=2, avg_price=3.0,
        unique_products=3, total_items=5, country_uk=0
    )
    print(f"\nCustomer 2 (Inactive, Infrequent, International):")
    print(f"  Prediction: {result['label']}")
    print(f"  Probability: {result['probability']:.2%}")

    # Example 3: Moderate customer
    result = predict_customer(
        recency=90, frequency=8, avg_quantity=6, avg_price=4.0,
        unique_products=40, total_items=200, country_uk=1
    )
    print(f"\nCustomer 3 (Moderate Activity):")
    print(f"  Prediction: {result['label']}")
    print(f"  Probability: {result['probability']:.2%}")
