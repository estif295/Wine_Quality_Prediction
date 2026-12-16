
import joblib
import pandas as pd

# 1. Load saved model
model = joblib.load("wine_quality_model.pkl")

# 2. Get wine information
print("\n===== WINE QUALITY PREDICTION =====")

fixed_acidity = float(input("Fixed acidity: "))
volatile_acidity = float(input("Volatile acidity: "))
citric_acid = float(input("Citric acid: "))
residual_sugar = float(input("Residual sugar: "))
chlorides = float(input("Chlorides: "))
free_sulfur_dioxide = float(input("Free sulfur dioxide: "))
total_sulfur_dioxide = float(input("Total sulfur dioxide: "))
density = float(input("Density: "))
ph = float(input("pH: "))
sulphates = float(input("Sulphates: "))
alcohol = float(input("Alcohol: "))
color = input("Wine color (red/white): ").lower()

# 3. Validate wine color
if color not in ["red", "white"]:
    raise ValueError("Wine color must be red or white.")

# 4. Convert color
color_value = 0 if color == "red" else 1

# 5. Prepare input with EXACT training column names
wine = pd.DataFrame([{
    "fixed_acidity": fixed_acidity,
    "volatile_acidity": volatile_acidity,
    "citric_acid": citric_acid,
    "residual_sugar": residual_sugar,
    "chlorides": chlorides,
    "free_sulfur_dioxide": free_sulfur_dioxide,
    "total_sulfur_dioxide": total_sulfur_dioxide,
    "density": density,
    "pH": ph,
    "sulphates": sulphates,
    "alcohol": alcohol,
    "color": color_value
}])

# 6. Predict quality
prediction = model.predict(wine)

# 7. Display result
print("\n===== PREDICTION RESULT =====")
print("Predicted wine quality:", round(prediction[0], 2))