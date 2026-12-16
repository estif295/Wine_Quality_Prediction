
import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import joblib

# Load trained model and dataset
model = joblib.load("wine_quality_model.pkl")
df = pd.read_csv("cleaned_wine_quality.csv")

# Feature names
feature_names = [
    "fixed_acidity",
    "volatile_acidity",
    "citric_acid",
    "residual_sugar",
    "chlorides",
    "free_sulfur_dioxide",
    "total_sulfur_dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol"
]

# Create main window
root = tk.Tk()
root.title("Wine Quality Prediction System")
root.geometry("650x700")
root.configure(bg="#f0f2f5")

# Main heading
title = tk.Label(
    root,
    text="WINE QUALITY PREDICTION",
    font=("Arial", 20, "bold"),
    bg="#f0f2f5",
    fg="#263b5e"
)
title.pack(pady=15)

# Input frame
frame = tk.Frame(root, bg="white", padx=25, pady=15)
frame.pack(padx=25, pady=10, fill="both", expand=True)

entries = {}

# Create 11 numerical input fields
for i, feature in enumerate(feature_names):
    label = tk.Label(
        frame,
        text=feature.replace("_", " ").title(),
        font=("Arial", 11),
        bg="white"
    )
    label.grid(row=i, column=0, sticky="w", pady=5)

    entry = tk.Entry(frame, font=("Arial", 11), width=25)
    entry.grid(row=i, column=1, pady=5, padx=15)

    entries[feature] = entry

# Wine color selection
tk.Label(
    frame,
    text="Wine Color",
    font=("Arial", 11),
    bg="white"
).grid(row=11, column=0, sticky="w", pady=5)

color_var = tk.StringVar(value="red")

color_box = ttk.Combobox(
    frame,
    textvariable=color_var,
    values=["red", "white"],
    state="readonly",
    width=22
)
color_box.grid(row=11, column=1, pady=5, padx=15)


# Prediction function
def predict_quality():
    try:
        features = {}

        # Get numerical values
        for feature in feature_names:
            value = float(entries[feature].get())

            minimum = df[feature].min()
            maximum = df[feature].max()

            if not minimum <= value <= maximum:
                messagebox.showerror(
                    "Invalid Input",
                    f"{feature} must be between {minimum} and {maximum}"
                )
                return

            features[feature] = value

        # Encode wine color
        features["color"] = (
            0 if color_var.get() == "red" else 1
        )

        # Prepare input
        wine = pd.DataFrame([features])

        # Predict
        prediction = model.predict(wine)[0]

        # Display result
        result_label.config(
            text=f"Predicted Wine Quality: {prediction:.2f}",
            fg="#167a45"
        )

    except ValueError:
        messagebox.showerror(
            "Invalid Input",
            "Please enter valid numerical values in all fields."
        )


# Predict button
predict_button = tk.Button(
    root,
    text="PREDICT QUALITY",
    font=("Arial", 13, "bold"),
    bg="#263b5e",
    fg="white",
    command=predict_quality,
    padx=20,
    pady=10
)
predict_button.pack(pady=10)

# Result label
result_label = tk.Label(
    root,
    text="Predicted Wine Quality: --",
    font=("Arial", 15, "bold"),
    bg="#f0f2f5"
)
result_label.pack(pady=15)

# Run application
root.mainloop()
