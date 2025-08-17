import streamlit as st
import fastf1
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime

# --- Debugging Point 1 ---
st.write("Script started. Importing libraries.")

# --- This function will train our best model ---
def train_best_model():
    st.write("Entering train_best_model function...")
    fastf1.Cache.enable_cache('./cache')
    st.write("Cache enabled.")
    
    schedule = fastf1.get_event_schedule(2024)
    st.write("Fetched 2024 schedule.")
    
    all_races_data = []
    for index, event in schedule.iterrows():
        if event['EventFormat'] == 'conventional':
            try:
                st.write(f"Processing {event['EventName']}...")
                session = fastf1.get_session(event['EventDate'].year, event['EventName'], 'R')
                session.load(telemetry=False, weather=False, messages=False)
                all_races_data.append(session.results)
            except Exception as e:
                st.write(f"Could not load {event['EventName']}: {e}")

    st.write("Data processing loop finished.")
    # (The rest of the function continues from here)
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
    st.write("Model training complete.")
    return model, driver_performance, X.columns

# --- Streamlit App Interface ---
st.title('🏎️ F1 Race Predictor')
st.write("This app uses a machine learning model to predict the outcome of the next F1 race.")

# --- Debugging Point 2 ---
st.write("App title displayed. About to call train_best_model.")

# Train the model
model, driver_skill_map, train_features = train_best_model()

# --- Debugging Point 3 ---
st.write("Model training function finished. Setting up prediction button.")

if st.button('Predict Next Race'):
    # (The prediction logic remains the same)
    pass # Placeholder for brevity, your prediction code is here