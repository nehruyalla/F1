import fastf1
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime

def train_best_model():
    print("Training our best model on 2024 season data...")
    fastf1.Cache.enable_cache('./cache')
    schedule = fastf1.get_event_schedule(2024)
    all_races_data = []

    for index, event in schedule.iterrows():
        if event['EventFormat'] == 'conventional':
            try:
                session = fastf1.get_session(event['EventDate'].year, event['EventName'], 'R')
                session.load(telemetry=False, weather=False, messages=False)
                all_races_data.append(session.results)
            except Exception:
                pass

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

def predict_race_results(event_to_predict, model, skill_map, train_cols):
    print(f"\n--- Predicting results for the {event_to_predict['EventName']} ---")
    
    quali_session = fastf1.get_session(event_to_predict['EventDate'].year, event_to_predict['EventName'], 'Q')
    quali_session.load(telemetry=False, weather=False, messages=False)
    
    quali_results = quali_session.results.copy()
    predict_data = quali_results[['DriverNumber', 'TeamName', 'GridPosition']].copy()
    predict_data_encoded = pd.get_dummies(predict_data, columns=['TeamName'])
    
    predict_data_encoded['DriverSkill'] = predict_data_encoded['DriverNumber'].map(skill_map)
    predict_data_encoded.fillna(0, inplace=True)
    
    for col in train_cols:
        if col not in predict_data_encoded.columns:
            predict_data_encoded[col] = 0
            
    predict_X = predict_data_encoded[train_cols]
    predictions = model.predict(predict_X)
    
    prediction_results = pd.DataFrame({
        'Driver': quali_results['Abbreviation'],
        'Team': quali_results['TeamName'],
        'PredictedPosition': predictions
    })
    prediction_results.sort_values(by='PredictedPosition', inplace=True)
    
    print(prediction_results.round(2))

    print("\n--- Predicted Podium 🏆 ---")
    top_3 = prediction_results.head(3).reset_index(drop=True)
    print(f"P1 🥇: {top_3.loc[0, 'Driver']} ({top_3.loc[0, 'Team']})")
    print(f"P2 🥈: {top_3.loc[1, 'Driver']} ({top_3.loc[1, 'Team']})")
    print(f"P3 🥉: {top_3.loc[2, 'Driver']} ({top_3.loc[2, 'Team']})")

# --- Main Logic ---
model, driver_skill_map, train_features = train_best_model()
schedule_2025 = fastf1.get_event_schedule(2025)
today = datetime.now().date()

try:
    future_events = schedule_2025[schedule_2025['EventDate'].dt.date >= today]
    next_race_event = future_events.iloc[0]
    predict_race_results(next_race_event, model, driver_skill_map, train_features)
except Exception as e:
    print(f"\nCould not get data for upcoming race: {e}")
    print("Falling back to predict the last completed race...")
    
    past_events = schedule_2025[schedule_2025['EventDate'].dt.date < today]
    last_race_event = past_events.iloc[-1]
    predict_race_results(last_race_event, model, driver_skill_map, train_features)