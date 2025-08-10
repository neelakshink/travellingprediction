import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

data = {
    'city': ['Mumbai', 'Delhi', 'Bangalore', 'Goa', 'Pune'],
    'avg_cost_per_night': [1000, 1500, 2000, 2500, 3000],
    'safety_score': [7, 8, 6, 9, 7],
    'wifi_quality': [6, 8, 7, 9, 8],
    'transport_cost_per_day': [200, 300, 250, 350, 400],
    'monthly_rent_budget_room': [8000, 10000, 12000, 15000, 18000],
    'meal_cost_average': [150, 200, 250, 300, 350],
    'co_working_spaces_available': [1, 1, 0, 1, 0],
    'daily_budget_minimum': [1500, 2000, 1800, 2500, 2200]
}
df = pd.DataFrame(data)

df['co_working_spaces_available'] = df['co_working_spaces_available'].astype(int)
features = [
    'avg_cost_per_night', 'safety_score', 'wifi_quality', 'transport_cost_per_day',
    'monthly_rent_budget_room', 'meal_cost_average', 'co_working_spaces_available'
]
X = df[features]
y = df['daily_budget_minimum']

model = LinearRegression()
model.fit(X, y)

print("Enter your city data to predict total budget:")
   
city_name = input("Enter city name: ")
avg_cost_per_night = float(input("Avg cost per night (₹): "))
safety_score = float(input("Safety score (1–10): "))
wifi_quality = float(input("Wi-Fi quality (1–10): "))
transport_cost_per_day = float(input("Transport cost per day (₹): "))
monthly_rent_budget_room = float(input("Monthly rent for a room (₹): "))
meal_cost_average = float(input("Average meal cost (₹): "))
co_working_input = input("Is coworking space available? (yes/no): ")
co_working_spaces_available = 1 if co_working_input.strip().lower() in ['yes', 'y'] else 0

num_days = int(input("How many days are you staying? (e.g. 30): "))

input_data = np.array([
    [avg_cost_per_night, safety_score, wifi_quality,
     transport_cost_per_day, monthly_rent_budget_room,
     meal_cost_average, co_working_spaces_available]
])
predicted_daily_budget = model.predict(input_data)[0]
total_budget = predicted_daily_budget * num_days

print(f"\n🧳 Estimated total survival budget for {num_days} days in {city_name}: ₹{round(total_budget):,}")

print("\nReference data used for training:")
print(df)
