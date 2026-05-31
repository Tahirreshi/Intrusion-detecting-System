import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from utils.feature_mapper import map_features

print("🚀 Training model...")

df = pd.read_csv("data/DDos.csv")

# Clean
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

# Target
df['label'] = df[' Label'].apply(lambda x: 1 if x != 'BENIGN' else 0)

# Features

X = map_features(df)
y = df['label']

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Model
model = RandomForestClassifier(n_estimators=100)
model.fit(X_scaled, y)

# Save
joblib.dump(model, "model/model.pkl")
joblib.dump(scaler, "model/scaler.pkl")
joblib.dump(X.columns.tolist(), "model/columns.pkl")

print("✅ Model trained & saved")