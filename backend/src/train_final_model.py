from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# 1. Load cleaned dataset
df = pd.read_csv(Path(__file__).resolve().parents[2] / "backend" / "dataset" / "cleaned_wine_quality.csv")

# 2. Separate features and target
X = df.drop("quality", axis=1)
y = df["quality"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)

# 4. Create Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

# 5. Train model
model.fit(X_train, y_train)

# 6. Save trained model
joblib.dump(model, Path(__file__).resolve().parents[2] / "backend" / "models" / "wine_quality_model.pkl")

print("Random Forest model trained successfully!")
print("Model saved as wine_quality_model.pkl")

