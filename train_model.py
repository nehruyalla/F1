import fastf1
import pandas
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import numpy as np

# --- Data Loading ---
pandas.set_option('display.max_columns', None)
fastf1.Cache.enable_cache('./cache')
session = fastf1.get_session(2023, 'Silverstone', 'R')
session.load()
results = session.results

# --- Feature Engineering ---
initial_features = results[['DriverNumber', 'GridPosition', 'TeamName', 'Position']]
data = initial_features.dropna().reset_index(drop=True)
data_encoded = pandas.get_dummies(data, columns=['TeamName'])

# --- Machine Learning Part ---
# Define our features (X) and target (y)
X = data_encoded.drop(columns=['DriverNumber', 'Position'])
y = data_encoded['Position']

# THE FIX: Convert X from a special fastf1 object to a standard pandas DataFrame.
X = X.copy()

# Now the rest of the script will work correctly.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
print(f"Mean Absolute Error with Team Data: {mae:.2f}")

results_df = X_test.copy()
results_df['Actual_Position'] = y_test
results_df['Predicted_Position'] = np.round(predictions)

print("\n--- Model Predictions vs. Actual Results ---")
print(results_df)