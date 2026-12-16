
import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import joblib
import math

# Load trained model and dataset
model = joblib.load("wine_quality_model.pkl")
df = pd.read_csv("cleaned_wine_quality.csv")

# Window
root = tk.Tk()
root.title("Wine Quality Prediction System")
root.geometry("1050x800")
root.minsize(750, 600)
root.configure(bg="#F3F6FA")

NAVY = "#172B4D"
GREEN = "#16845B"
PINK = "#E83E70"
WHITE = "#FFFFFF"
BG = "#F3F6FA"

# Features
features = [
    ("Fixed Acidity", "fixed_acidity", 1),
    ("Volatile Acidity", "volatile_acidity", 2),
    ("Citric Acid", "citric_acid", 2),
    ("Residual Sugar", "residual_sugar", 1),
    ("Chlorides", "chlorides", 3),
    ("Free Sulfur Dioxide", "free_sulfur_dioxide", 0),
    ("Total Sulfur Dioxide", "total_sulfur_dioxide", 0),
    ("Density", "density", 5),
    ("pH", "pH", 2),
    ("Sulphates", "sulphates", 2),
    ("Alcohol", "alcohol", 1),
]

sliders = {}

# Header
header = tk.Frame(root, bg=NAVY, height=85)
header.pack(fill="x")
header.pack_propagate(False)

tk.Label(
    header,
    text="WINE QUALITY PREDICTION",
    font=("Arial", 21, "bold"),
    bg=NAVY,
    fg=WHITE
).pack(pady=(12, 3))

tk.Label(
    header,
    text="Machine Learning Based Prediction System",
    font=("Arial", 10),
    bg=NAVY,
    fg=WHITE
).pack()

# Section title
tk.Label(
    root,
    text="Adjust Wine Characteristics",
    font=("Arial", 16, "bold"),
    bg=BG,
    fg=NAVY
).pack(anchor="w", padx=25, pady=10)

# Scrollable input area
scroll_frame = tk.Frame(root, bg=BG)
scroll_frame.pack(fill="both", expand=True, padx=20)

canvas = tk.Canvas(
    scroll_frame,
    bg=BG,
    highlightthickness=0
)

scrollbar = ttk.Scrollbar(
    scroll_frame,
    orient="vertical",
    command=canvas.yview
)

canvas.configure(yscrollcommand=scrollbar.set)

scrollbar.pack(side="right", fill="y")
canvas.pack(side="left", fill="both", expand=True)

input_card = tk.Frame(
    canvas,
    bg=WHITE,
    padx=20,
    pady=15
)

window_id = canvas.create_window(
    (0, 0),
    window=input_card,
    anchor="nw"
)

def update_scroll_region(event=None):
    canvas.configure(scrollregion=canvas.bbox("all"))

def resize_input_card(event):
    canvas.itemconfigure(window_id, width=event.width)

input_card.bind("<Configure>", update_scroll_region)
canvas.bind("<Configure>", resize_input_card)

# Mouse wheel scrolling
def mouse_wheel(event):
    canvas.yview_scroll(
        int(-1 * (event.delta / 120)),
        "units"
    )

canvas.bind_all("<MouseWheel>", mouse_wheel)

# Create slider function
def create_slider(parent, label, feature, minimum,
                  maximum, initial, decimals, row, column):

    section = tk.Frame(parent, bg=WHITE)
    section.grid(
        row=row,
        column=column,
        padx=15,
        pady=12,
        sticky="ew"
    )

    tk.Label(
        section,
        text=label,
        font=("Arial", 10, "bold"),
        bg=WHITE,
        fg=NAVY
    ).pack(anchor="w")

    value_label = tk.Label(
        section,
        text=f"{initial:.{decimals}f}",
        font=("Arial", 12, "bold"),
        bg=WHITE,
        fg=PINK
    )
    value_label.pack(anchor="e")

    variable = tk.DoubleVar(value=initial)

    def update_value(value):
        value_label.config(
            text=f"{float(value):.{decimals}f}"
        )

    slider = tk.Scale(
        section,
        from_=minimum,
        to=maximum,
        orient="horizontal",
        variable=variable,
        resolution=10 ** (-decimals),
        showvalue=False,
        sliderlength=22,
        length=350,
        troughcolor="#E5EAF1",
        activebackground=PINK,
        bg=WHITE,
        highlightthickness=0,
        command=update_value
    )

    slider.pack(fill="x")

    range_frame = tk.Frame(section, bg=WHITE)
    range_frame.pack(fill="x")

    tk.Label(
        range_frame,
        text=f"Min: {minimum:.{decimals}f}",
        font=("Arial", 8),
        bg=WHITE,
        fg="#667085"
    ).pack(side="left")

    tk.Label(
        range_frame,
        text=f"Max: {maximum:.{decimals}f}",
        font=("Arial", 8),
        bg=WHITE,
        fg="#667085"
    ).pack(side="right")

    sliders[feature] = variable

# Create 11 numerical sliders
for i, (label, feature, decimals) in enumerate(features):

    column = i % 2
    row = i // 2

    create_slider(
        input_card,
        label,
        feature,
        float(df[feature].min()),
        float(df[feature].max()),
        float(df[feature].median()),
        decimals,
        row,
        column
    )

# 12th input: Wine Color slider
create_slider(
    input_card,
    "Wine Color (0 = Red, 1 = White)",
    "color",
    0,
    1,
    0,
    0,
    5,
    0
)

input_card.grid_columnconfigure(0, weight=1)
input_card.grid_columnconfigure(1, weight=1)

# Fixed bottom area
bottom = tk.Frame(root, bg=BG, padx=20, pady=10)
bottom.pack(fill="x", side="bottom")

# Prediction function
def predict_quality():
    try:
        data = {}

        for _, feature, _ in features:
            value = float(sliders[feature].get())

            if not math.isfinite(value):
                messagebox.showerror(
                    "Invalid Input",
                    f"Invalid value for {feature}"
                )
                return

            minimum = float(df[feature].min())
            maximum = float(df[feature].max())

            if not minimum <= value <= maximum:
                messagebox.showerror(
                    "Invalid Range",
                    f"{feature} must be between "
                    f"{minimum} and {maximum}"
                )
                return

            data[feature] = value

        # Wine color
        data["color"] = int(sliders["color"].get())

        # Prepare input in training feature order
        wine = pd.DataFrame([data])

        expected_columns = [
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
            "alcohol",
            "color"
        ]

        wine = wine[expected_columns]

        # Predict
        prediction = model.predict(wine)[0]

        result_label.config(
            text=f"Predicted Quality: {prediction:.2f}",
            fg=GREEN
        )

        status_label.config(
            text="Prediction completed successfully",
            fg=GREEN
        )

    except Exception as error:
        messagebox.showerror(
            "Prediction Error",
            str(error)
        )

# Reset function
def reset_values():
    for _, feature, _ in features:
        sliders[feature].set(
            float(df[feature].median())
        )

    sliders["color"].set(0)

    result_label.config(
        text="Predicted Quality: --",
        fg=NAVY
    )

    status_label.config(
        text="Adjust the sliders to begin",
        fg="#667085"
    )

# Buttons
button_frame = tk.Frame(bottom, bg=BG)
button_frame.pack()

tk.Button(
    button_frame,
    text="PREDICT QUALITY",
    font=("Arial", 11, "bold"),
    bg=GREEN,
    fg=WHITE,
    relief="flat",
    cursor="hand2",
    padx=25,
    pady=10,
    command=predict_quality
).pack(side="left", padx=8)

tk.Button(
    button_frame,
    text="RESET",
    font=("Arial", 11, "bold"),
    bg="#E5EAF1",
    fg=NAVY,
    relief="flat",
    cursor="hand2",
    padx=25,
    pady=10,
    command=reset_values
).pack(side="left", padx=8)

# Prediction result
result_label = tk.Label(
    bottom,
    text="Predicted Quality: --",
    font=("Arial", 17, "bold"),
    bg=BG,
    fg=NAVY
)
result_label.pack(pady=(8, 2))

status_label = tk.Label(
    bottom,
    text="Adjust the sliders to begin",
    font=("Arial", 9),
    bg=BG,
    fg="#667085"
)
status_label.pack()

root.mainloop()
