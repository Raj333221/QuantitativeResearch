import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import csv

def predict_expected_loss(features, model, loan_amt):
    """
    Predicts the Probability of Default (PD) and calculates the Expected Loss (EL).
    Parameters:
    - features (array): Feature array [credit_lines, loan_amt, total_debt, income, years_employed, fico_score]
    - model: Trained LogisticRegression model
    - loan_amt (float): Outstanding loan amount
    Returns:
    - pd_val (float): Probability of default (0 to 1)
    - expected_loss (float): Expected loss in currency units
    """
    # 1. Reshape features for prediction
    features_reshaped = features.reshape(1, -1)
    # 2. Predict Probability of Default (PD)
    # The [0][1] index gets the probability of the positive class (default=1)
    pd_val = model.predict_proba(features_reshaped)[0][1]
    # 3. Calculate Expected Loss (EL)
    # EL = PD * Exposure * (1 - Recovery Rate)
    # Recovery Rate is 10%, so (1 - 0.10) = 0.90
    recovery_rate = 0.10
    expected_loss = pd_val * loan_amt * (1 - recovery_rate)
    # 4. Return the predicted PD and expected loss
    return pd_val, expected_loss

def main():
    # Load the loan data
    df = pd.read_csv('Task 3 and 4_Loan_Data.csv')
    # Separate features and target
    feature_cols = ['credit_lines_outstanding', 'loan_amt_outstanding', 'total_debt_outstanding', 
                    'income', 'years_employed', 'fico_score']
    X = df[feature_cols].values
    y = df['default'].values
    # Standardize features for better model performance
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    # Train Logistic Regression model
    model = LogisticRegression(random_state=42)
    model.fit(X_scaled, y)
    # Make predictions on the entire dataset
    output_records = []
    
    for idx, row in df.iterrows():
        customer_id = row['customer_id']
        credit_lines = row['credit_lines_outstanding']
        loan_amt = row['loan_amt_outstanding']
        total_debt = row['total_debt_outstanding']
        income = row['income']
        years_employed = row['years_employed']
        fico_score = row['fico_score']
        actual_default = row['default'] 
        # Prepare and scale features
        features = np.array([credit_lines, loan_amt, total_debt, income, years_employed, fico_score])
        features_scaled = scaler.transform([features])[0]
        # Get predictions
        pd_val, expected_loss = predict_expected_loss(features_scaled, model, loan_amt)
        # Store record
        output_records.append({
            'customer_id': customer_id,
            'credit_lines_outstanding': credit_lines,
            'loan_amt_outstanding': loan_amt,
            'total_debt_outstanding': total_debt,
            'income': income,
            'years_employed': years_employed,
            'fico_score': fico_score,
            'actual_default': actual_default,
            'predicted_pd': round(pd_val, 6),
            'expected_loss': round(expected_loss, 2)
        })
    # Write output to CSV file
    output_filename = 'ldrp_model_output.csv'
    fieldnames = ['customer_id', 'credit_lines_outstanding', 'loan_amt_outstanding', 
                  'total_debt_outstanding', 'income', 'years_employed', 'fico_score', 
                  'actual_default', 'predicted_pd', 'expected_loss']
    
    with open(output_filename, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_records)
    
    print(f"Output file '{output_filename}' created successfully with {len(output_records)} records.")
    print(f"Model accuracy on training data: {model.score(X_scaled, y):.4f}")

if __name__ == '__main__':
    main()