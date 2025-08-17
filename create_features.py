import fastf1
import pandas

pandas.set_option('display.max_columns',None)

fastf1.Cache.enable_cache('/Users/nehruyalla/Desktop/f1_project/cache')  #setups cache and store the data and no redownload

Session = fastf1.get_session(2023,'silverstone','R')
Session.load()
results = Session.results

initial_features = results[['BroadcastName','DriverNumber','GridPosition','Position']]

print("--- Intial Feature Set ---")
print(initial_features)

print("\n---Data Types ---")
print(initial_features.dtypes)


