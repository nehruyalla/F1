import fastf1
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn .ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import numpy as np

pd.set_option('display.max_columns', None)
fastf1.Cache.enable_cache('./cache')
schedule = fastf1.get_event_schedule(2023)
all_races_data =[]


for index, event in schedule.iterrows():
    if event['EventFormat'] == 'conventional':
        try:
            print(f"processing{event['EventName']}...")
            quali_session = fastf1.get_session(event['EventDate'].year, event['EventName'], 'Q')
            race_session = fastf1.get_session(event['EventDate'].year, event['EventName'], 'R')
            quali_session.load(telemetry=False, weather=False )
            race_session.load(telemetry=False, weather=False)


            quali_results = quali_session.results[['DriverNumber', 'Q1','Q2','Q3']]
            race_results= race_session.results[['DriverNumber', 'GridPosition', 'TeamName', 'Position']]

            merged_results = pd.merge(race_results,quali_results, on='DriverNumber')
            all_races_data.append(merged_results)
        except Exception as e:
            print(f" could not load data for {event['EventName']}: {e}")

combined_data = pd.concat(all_races_data,ignore_index=True)

data = combined_data.dropna(subset=['Position']).copy()

for col in ['Q1','Q2','Q3']:
    data[col] = data[col].dt.total_seconds()

data.fillna(999, inplace=True)
data_encoded = pd.get_dummies(data,columns=['TeamName'])
X = data_encoded.drop(columns=['DriverNumber', 'Position'])
y = data_encoded['Position']
X = X.copy()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100, min_samples_split=5, random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
print("-" * 30)
print(f"MAE with Qualifying Times: {mae:.2f}")
print("-" * 30)
