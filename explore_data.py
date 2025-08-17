import fastf1
import pandas

pandas.set_option('display.max_columns', None)
fastf1.Cache.enable_cache('./cache')

session = fastf1.get_session(2023, 'silverstone', 'R')
session.load()

print("--- Raw Race Results ----")
race_results = session.results
print(race_results.head())
print("\n")

print("--- Raw Weather Results ----")
weather_results = session._weather_data
print(weather_results.head())
print("\n")

print("--- Raw Telemetry Data for One Lap ---")
fastest_lap = session.laps.pick_fastest()
telemetry = fastest_lap.get_car_data()  # Time and distance index
print(telemetry.head())

