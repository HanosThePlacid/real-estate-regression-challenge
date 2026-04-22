# Real Estate Price Prediction (Regression Challenge)

Predicting the selling price of a residential property based on age, amenities, and location.

**Dataset**: UCI Real Estate Valuation (Yeh & Hsu, 2018)  
Price per unit = house price of 3.3 m² area.

## What I Learnt

- First view of label histogram → Question: Is it always worth removing outliers from the target?
- Numeric correlations helped distinguish features → Question: Is deciding whether a numeric feature should be treated as categorical only based on experience, or is there a clear method?
- Standard train/test split is 70/30 (or 80/20)
- Practised preprocessing numeric features with scaling and building a Pipeline
- RandomForestRegressor gave the best result (RMSE < 7)
- Model predictions can change slightly each time you retrain

## Questions I Had While Solving It

- Is it always good to remove outliers from the label?
- How to decide if a numeric-looking feature (like transaction_date or local_convenience_stores) should be treated as categorical?

## Requirements
```bash
pip install -r requirements.txt