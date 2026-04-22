import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

from sklearn.linear_model import Lasso
from sklearn.tree import DecisionTreeRegressor, export_text
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor


data = pd.read_csv('data/real_estate.csv')
X = data[['transaction_date','house_age','transit_distance','local_convenience_stores','latitude','longitude']].values
y = data['price_per_unit'].values

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.30, random_state=0)


print(f'Training Set: {X_train.shape[0]} rows')
print(f'Test Set: {X_test.shape[0]} rows\n')

model = Lasso().fit(X_train,y_train)
predictions = model.predict(X_test)


print("Lasso Regression:")
print("MSE:", mean_squared_error(y_test, predictions))
print("RMSE:", np.sqrt(mean_squared_error(y_test, predictions)))
print("R2:", r2_score(y_test, predictions))

plt.scatter(y_test, predictions)
plt.xlabel('Actual Labels')
plt.ylabel('Predicted Labels')
plt.title('Lasso Regression Predictions')
plt.plot(y_test, np.poly1d(np.polyfit(y_test, predictions, 1))(y_test), color='magenta')
plt.show()

model2 = DecisionTreeRegressor(random_state=0).fit(X_train,y_train)
print("\nDecision Tree:")
print("MSE:", mean_squared_error(y_test, model2.predict(X_test)))
print("RMSE:", np.sqrt(mean_squared_error(y_test, model2.predict(X_test))))
print("R2:", r2_score(y_test, model2.predict(X_test)))

tree = export_text(model2, max_depth=3)
#print("\nDecision Tree (first 3 levels):\n", tree)

model3 = RandomForestRegressor(random_state=0).fit(X_train, y_train)
predictions = model3.predict(X_test)

print("\nRandom Forest:")
print("MSE:", mean_squared_error(y_test, predictions))
print("RMSE:", np.sqrt(mean_squared_error(y_test, predictions)))
print("R2:", r2_score(y_test, predictions))
plt.scatter(y_test, predictions)
plt.xlabel('Actual Labels')
plt.ylabel('Predicted Labels')
plt.title('Random Forest Predictions')
plt.plot(y_test, np.poly1d(np.polyfit(y_test, predictions, 1))(y_test), color='magenta')
plt.show()


model4 = GradientBoostingRegressor(random_state=0).fit(X_train,y_train)
predictions = model4.predict(X_test)

print("\nGradient Boosting:")
print("MSE:", mean_squared_error(y_test, predictions))
print("RMSE:", np.sqrt(mean_squared_error(y_test, predictions)))
print("R2:", r2_score(y_test, predictions))
plt.scatter(y_test, predictions)
plt.xlabel('Actual Labels')
plt.ylabel('Predicted Labels')
plt.title('Gradient Boosting Predictions')
plt.plot(y_test, np.poly1d(np.polyfit(y_test, predictions, 1))(y_test), color='magenta')
plt.show()