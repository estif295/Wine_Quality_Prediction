from pathlib import Path

import joblib
import pandas as pd

# 1. Load trained model and cleaned dataset
model = joblib.load(Path(__file__).resolve().parents[2] / "backend" / "models" / "wine_quality_model.pkl")
df = pd.read_csv(Path(__file__).resolve().parents[2] / "backend" / "dataset" / "cleaned_wine_quality.csv")

print("\n===== WINE QUALITY PREDICTION =====")

# 2. Get input values
features = {
    "fixed_acidity": float(input("Fixed acidity: ")),
    "volatile_acidity": float(input("Volatile acidity: ")),
    "citric_acid": float(input("Citric acid: ")),
    "residual_sugar": float(input("Residual sugar: ")),
    "chlorides": float(input("Chlorides: ")),
    "free_sulfur_dioxide": float(input("Free sulfur dioxide: ")),
    "total_sulfur_dioxide": float(input("Total sulfur dioxide: ")),
    "density": float(input("Density: ")),
    "pH": float(input("pH: ")),
    "sulphates": float(input("Sulphates: ")),
    "alcohol": float(input("Alcohol: "))
}

color = input("Wine color (red/white): ").strip().lower()

# 3. Validate wine color
if color not in ["red", "white"]:
    print("\nERROR: Wine color must be red or white.")
    raise SystemExit

features["color"] = 0 if color == "red" else 1

# 4. Validate all input ranges
errors = []

for column, value in features.items():

    minimum = df[column].min()
    maximum = df[column].max()

    if value < minimum or value > maximum:
        errors.append(
            f"{column}: entered {value}, "
            f"allowed range: {minimum} to {maximum}"
        )

# 5. Display all errors
if errors:
    print("\n===== INVALID INPUTS =====")

    for error in errors:
        print("ERROR:", error)

    print("\nPlease run the program again with valid values.")
    raise SystemExit

# 6. Prepare input data
wine = pd.DataFrame([features])

# 7. Predict wine quality
prediction = model.predict(wine)

# 8. Display result
print("\n===== PREDICTION RESULT =====")
print("Predicted wine quality:", round(prediction[0], 2))
print("\nPrediction completed successfully!")

