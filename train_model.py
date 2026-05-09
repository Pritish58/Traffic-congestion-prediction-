import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset
data = pd.read_csv("traffic_data.csv")

# -------- Create traffic level from vehicle count --------
def get_level(v):
    if v < 70:
        return 0
    elif v < 110:
        return 1
    else:
        return 2
        
data["traffic_level"] = data["vehicle_count"].apply(get_level)

# -------- Features --------
X = data[["time", "vehicle_count"]]
y = data["traffic_level"]

# -------- Train model --------
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X, y)

# -------- Save model --------
pickle.dump(model, open("traffic_model.pkl", "wb"))

print("Model trained successfully!")