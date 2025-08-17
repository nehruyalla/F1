import fastf1
import pandas
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import numpy as np
import matplotlib.pyplot as plt

# --- Data Loading and Preparation ---
pandas.set_option('display.max_columns', None)
fastf1.Cache.enable_cache('./cache')

# Get the schedule for the 2023 season
schedule = fastf1.get_event_schedule(2023)

all_races_data = [] # Initialize an empty list to store data from all races

# Loop through each event in the schedule
for index, event in schedule.iterrows():
    # We only want to look at race events, not testing
    if event['EventFormat'] == 'conventional':
        try:
            print(f"Processing {event['EventName']}...")
            
            session = fastf1.get_session(event['EventDate'].year, event['EventName'], 'R')
            session.load()
            results = session.results

            # Select the features we need
            race_features = results[['DriverNumber', 'GridPosition', 'TeamName', 'Position']]
            all_races_data.append(race_features)
        except Exception as e:
            print(f"  Could not load data for {event['EventName']}: {e}")

# Combine the data from all races into a single DataFrame
combined_data = pandas.concat(all_races_data, ignore_index=True)

# --- Feature Engineering ---
data = combined_data.dropna().reset_index(drop=True)
data_encoded = pandas.get_dummies(data, columns=['TeamName'])

# --- Machine Learning Part ---
X = data_encoded.drop(columns=['DriverNumber', 'Position'])
y = data_encoded['Position']
X = X.copy()

# Split, train, and evaluate the model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100,min_samples_split=5,random_state=42)

model.fit(X_train, y_train)
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
print("-" * 30)
print(f"Mean Absolute Error on Full Season Data: {mae:.2f}")
print("-" * 30)

importances = pandas.Series(model.feature_importances_,index=X.columns)

plt.figure(figsize=(10,8))
importances.sort_values().plot(kind='barh')
plt.title('Feature Importances')
plt.xlabel('Importance')
plt.tight_layout()
plt.show()