import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

data = pd.read_csv('data/real_estate.csv')

X = data.drop('price_per_unit', axis=1).values
y = data['price_per_unit'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

model = RandomForestRegressor(
    n_estimators=500,
    random_state=0,
    n_jobs=-1
).fit(X_train, y_train)

rmse = np.sqrt(mean_squared_error(y_test, model.predict(X_test)))
print("Final RMSE:", round(rmse, 4))