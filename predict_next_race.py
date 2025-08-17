import fastf1
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import numpy as np
from datetime import datetime

# --- This function will train our best model ---
def train_best_model():
    print("Training our best model on 2024 season data...")
    fastf1.Cache.enable_cache('./cache')
    schedule = fastf1.get_event_schedule(2024)
    all_races_data = []

    for index, event in schedule.iterrows():
        if event['EventFormat'] == 'conventional':
            # FIX: Correctly indent the try...except block
            try:
                session = fastf1.get_session(event['EventDate'].year, event['EventName'], 'R')
                session.load(telemetry=False, weather=False, messages=False)
                all_races_data.append(session.results)
            except Exception:
                pass # Ignore races that fail to load
    
    combined_data = pd.concat(all_races_data, ignore_index=True)
    data = combined_data.dropna(subset=['Position', 'GridPosition']).copy()
    data['Position'] = pd.to_numeric(data['Position'])
    data['GridPosition'] = pd.to_numeric(data['GridPosition'])
    data_encoded = pd.get_dummies(data, columns=['TeamName'])

    features_to_use = ['GridPosition'] + [col for col in data_encoded.columns if 'TeamName_' in col]
    X = data_encoded[features_to_use + ['DriverNumber']]
    y = data_encoded['Position']

    driver_performance = X.groupby('DriverNumber').apply(lambda x: (x['GridPosition'] - y.loc[x.index]).mean())
    X['DriverSkill'] = X['DriverNumber'].map(driver_performance)
    X.fillna(0, inplace=True)
    X = X.drop(columns=['DriverNumber'])

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    print("Model training complete.")
    return model, driver_performance, X.columns

# --- Main Prediction Logic ---
model, driver_skill_map, train_features = train_best_model()

print("\nFinding next race...")
schedule_2025 = fastf1.get_event_schedule(2025)
today = datetime.now().date()
future_events = schedule_2025[schedule_2025['EventDate'].dt.date >= today]

if future_events.empty:
    print("No upcoming races found for the 2025 season.")
else:
    next_race_event = future_events.iloc[0]
    print(f"Next race is the {next_race_event['EventName']}")

    try:
        quali_session = fastf1.get_session(next_race_event['EventDate'].year, next_race_event['EventName'], 'Q')
        quali_session.load(telemetry=False, weather=False, messages=False)
        
        quali_results = quali_session.results.copy()
        
        predict_data = quali_results[['DriverNumber', 'TeamName', 'GridPosition']].copy()
        predict_data_encoded = pd.get_dummies(predict_data, columns=['TeamName'])
        
        predict_data_encoded['DriverSkill'] = predict_data_encoded['DriverNumber'].map(driver_skill_map)
        predict_data_encoded.fillna(0, inplace=True)
        
        for col in train_features:
            if col not in predict_data_encoded.columns:
                predict_data_encoded[col] = 0
        
        predict_X = predict_data_encoded[train_features]
        predictions = model.predict(predict_X)
        
        prediction_results = pd.DataFrame({
            'Driver': quali_results['Abbreviation'],
            'PredictedPosition': predictions
        })
        
        prediction_results.sort_values(by='PredictedPosition', inplace=True)
        
        print("\n--- PREDICTED RACE RESULTS ---")
        print(prediction_results.round(2))

        print("\n--- PREDICTED TOP 3 ---")
        top_3 = prediction_results.head(3)
        print(f"P1: {top_3.iloc[0]['Driver']}")
        print(f"P2: {top_3.iloc[1]['Driver']}")
        print(f"P3: {top_3.iloc[2]['Driver']}")

    except Exception as e:
        print(f"\nCould not get qualifying data for {next_race_event['EventName']}.")
        print("This usually means qualifying has not happened yet. Please run again after the session.")