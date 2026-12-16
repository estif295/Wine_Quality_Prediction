
import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import joblib
import math

# Load model and dataset
model = joblib.load("wine_quality_model.pkl")
df = pd.read_csv("cleaned_wine_quality.csv")

# Window
root = tk.Tk()
root.title("Wine Quality Prediction System")
root.geometry("950x720")
root.configure(bg="#F3F6FA")
root.resizable(False, False)

# Colors
NAVY = "#172B4D"
GREEN = "#16845B"
WHITE = "#FFFFFF"
BG = "#F3F6FA"
GRAY = "#667085"

# Header
header = tk.Frame(root, bg=NAVY, height=110)
header.pack(fill="x")
header.pack_propagate(False)

tk.Label(
    header,
    text="WINE QUALITY PREDICTION",
    font=("Arial", 23, "bold"),
    fg=WHITE,
    bg=NAVY
).pack(pady=(20, 5))

tk.Label(
    header,
    text="Machine Learning Based Quality Prediction System",
    font=("Arial", 11),
    fg="#D0D9E8",
    bg=NAVY
).pack()

# Main content
main = tk.Frame(root, bg=BG, padx=30, pady=20)
main.pack(fill="both", expand=True)

tk.Label(
    main,
    text="Enter Wine Characteristics",
    font=("Arial", 17, "bold"),
    bg=BG,
    fg=NAVY
).pack(anchor="w", pady=(0, 15))

# Input card
card = tk.Frame(main, bg=WHITE, padx=25, pady=20)
card.pack(fill="x")

features = [
    ("Fixed Acidity", "fixed_acidity"),
    ("Volatile Acidity", "volatile_acidity"),
    ("Citric Acid", "citric_acid"),
    ("Residual Sugar", "residual_sugar"),
    ("Chlorides", "chlorides"),
    ("Free Sulfur Dioxide", "free_sulfur_dioxide"),
    ("Total Sulfur Dioxide", "total_sulfur_dioxide"),
    ("Density", "density"),
    ("pH", "pH"),
    ("Sulphates", "sulphates"),
    ("Alcohol", "alcohol")
]

entries = {}

# Two-column input layout
for i, (label_text, feature) in enumerate(features):
    column = 0 if i < 6 else 1
    row = i if i < 6 else i - 6

    section = tk.Frame(card, bg=WHITE)
    section.grid(
        row=row,
        column=column,
        padx=15,
        pady=9,
        sticky="w"
    )

    tk.Label(
        section,
        text=label_text,
        font=("Arial", 10, "bold"),
        bg=WHITE,
        fg=GRAY,
        width=23,
        anchor="w"
    ).pack(anchor="w")

    entry = tk.Entry(
        section,
        font=("Arial", 12),
        width=27,
        relief="solid",
        bd=1
    )
    entry.pack(ipady=6)

    entries[feature] = entry

card.grid_columnconfigure(0, weight=1)
card.grid_columnconfigure(1, weight=1)

# Wine color
color_section = tk.Frame(card, bg=WHITE)
color_section.grid(
    row=6,
    column=0,
    padx=15,
    pady=9,
    sticky="w"
)

tk.Label(
    color_section,
    text="Wine Color",
    font=("Arial", 10, "bold"),
    bg=WHITE,
    fg=GRAY,
    width=23,
    anchor="w"
).pack(anchor="w")

color_var = tk.StringVar(value="Red")

color_box = ttk.Combobox(
    color_section,
    textvariable=color_var,
    values=["Red", "White"],
    state="readonly",
    width=25,
    font=("Arial", 11)
)
color_box.pack(ipady=5)

# Prediction function
def predict_quality():
    try:
        data = {}

        for _, feature in features:
            value = float(entries[feature].get())

            if not math.isfinite(value):
                messagebox.showerror(
                    "Invalid Input",
                    f"Enter a valid number for {feature}."
                )
                return

            minimum = df[feature].min()
            maximum = df[feature].max()

            if value < minimum or value > maximum:
                messagebox.showerror(
                    "Invalid Range",
                    f"{feature}\n\n"
                    f"Allowed range: {minimum} to {maximum}"
                )
                return

            data[feature] = value

        # Encode wine color
        data["color"] = (
            0 if color_var.get() == "Red" else 1
        )

        # Prepare data
        wine = pd.DataFrame([data])

        # Predict
        prediction = model.predict(wine)[0]

        result_label.config(
            text=f"{prediction:.2f}",
            fg=GREEN
        )

        status_label.config(
            text="Prediction completed successfully",
            fg=GREEN
        )

    except ValueError:
        messagebox.showerror(
            "Input Error",
            "Please enter numerical values in all fields."
        )

# Buttons
button_frame = tk.Frame(main, bg=BG)
button_frame.pack(pady=18)

tk.Button(
    button_frame,
    text="PREDICT QUALITY",
    font=("Arial", 12, "bold"),
    bg=GREEN,
    fg=WHITE,
    activebackground="#116B49",
    activeforeground=WHITE,
    relief="flat",
    cursor="hand2",
    padx=35,
    pady=12,
    command=predict_quality
).pack(side="left", padx=10)

def clear_fields():
    for entry in entries.values():
        entry.delete(0, tk.END)

    color_var.set("Red")
    result_label.config(text="--", fg=NAVY)
    status_label.config(text="Enter wine characteristics to begin", fg=GRAY)

tk.Button(
    button_frame,
    text="CLEAR",
    font=("Arial", 12, "bold"),
    bg="#E5EAF1",
    fg=NAVY,
    relief="flat",
    cursor="hand2",
    padx=35,
    pady=12,
    command=clear_fields
).pack(side="left", padx=10)

# Result card
result_card = tk.Frame(
    main,
    bg=WHITE,
    padx=20,
    pady=12
)
result_card.pack(fill="x")

tk.Label(
    result_card,
    text="PREDICTED WINE QUALITY",
    font=("Arial", 11, "bold"),
    bg=WHITE,
    fg=GRAY
).pack()

result_label = tk.Label(
    result_card,
    text="--",
    font=("Arial", 28, "bold"),
    bg=WHITE,
    fg=NAVY
)
result_label.pack()

status_label = tk.Label(
    result_card,
    text="Enter wine characteristics to begin",
    font=("Arial", 10),
    bg=WHITE,
    fg=GRAY
)
status_label.pack()

# Footer
tk.Label(
    root,
    text="Wine Quality Prediction | Random Forest Regression",
    font=("Arial", 9),
    bg=BG,
    fg=GRAY
).pack(pady=8)

root.mainloop()
