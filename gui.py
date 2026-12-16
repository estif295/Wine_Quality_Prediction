
import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import joblib
import os
import math

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_FILE = os.path.join(BASE_DIR, "cleaned_wine_quality.csv")
MODEL_FILE = os.path.join(BASE_DIR, "wine_quality_model.pkl")

FEATURES = [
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

FEATURE_LABELS = {
    "fixed_acidity": "Fixed Acidity",
    "volatile_acidity": "Volatile Acidity",
    "citric_acid": "Citric Acid",
    "residual_sugar": "Residual Sugar",
    "chlorides": "Chlorides",
    "free_sulfur_dioxide": "Free Sulfur Dioxide",
    "total_sulfur_dioxide": "Total Sulfur Dioxide",
    "density": "Density",
    "pH": "pH",
    "sulphates": "Sulphates",
    "alcohol": "Alcohol",
    "color": "Wine Color"
}

FEATURE_ICONS = {
    "fixed_acidity": "⚗",
    "volatile_acidity": "🧪",
    "citric_acid": "🍋",
    "residual_sugar": "◇",
    "chlorides": "💧",
    "free_sulfur_dioxide": "☁",
    "total_sulfur_dioxide": "☁",
    "density": "⏱",
    "pH": "💧",
    "sulphates": "♧",
    "alcohol": "%",
    "color": "🎨"
}

BG = "#F0F2FA"
BURGUNDY = "#85002F"
DARK_BURGUNDY = "#57001F"
PINK = "#D91E63"
LIGHT_PINK = "#FCE2EB"
NAVY = "#101B42"
WHITE = "#FFFFFF"
GREY = "#C9CBD6"


# ============================================================
# LOAD DATA AND MODEL
# ============================================================

if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(
        f"Dataset not found: {DATA_FILE}"
    )

if not os.path.exists(MODEL_FILE):
    raise FileNotFoundError(
        f"Model not found: {MODEL_FILE}"
    )

df = pd.read_csv(DATA_FILE)
model = joblib.load(MODEL_FILE)

missing_features = [f for f in FEATURES if f not in df.columns]

if missing_features:
    raise ValueError(
        f"Missing dataset columns: {missing_features}"
    )

# Use the exact feature order used during model training.
if hasattr(model, "feature_names_in_"):
    MODEL_FEATURES = list(model.feature_names_in_)
else:
    MODEL_FEATURES = FEATURES.copy()

# Dataset ranges and default values.
RANGES = {}
DEFAULTS = {}

for feature in FEATURES:
    if feature == "color":
        RANGES[feature] = (0, 1)
        DEFAULTS[feature] = 0
    else:
        RANGES[feature] = (
            float(df[feature].min()),
            float(df[feature].max())
        )
        DEFAULTS[feature] = float(df[feature].median())


# ============================================================
# MAIN WINDOW
# ============================================================

root = tk.Tk()
root.title("Wine Quality Prediction System")
root.geometry("1280x1050")
root.minsize(950, 720)
root.configure(bg=BG)

try:
    root.state("zoomed")
except tk.TclError:
    pass


# ============================================================
# DECORATIVE GRAPE DRAWING
# ============================================================

def draw_grapes(canvas, x, y, scale=1):
    """Draw a decorative bunch of grapes."""

    grape_color = "#4B073F"
    leaf_color = "#5E9B27"

    # Leaves
    canvas.create_oval(
        x - 25 * scale,
        y - 45 * scale,
        x + 12 * scale,
        y - 10 * scale,
        fill=leaf_color,
        outline=""
    )

    canvas.create_oval(
        x + 2 * scale,
        y - 48 * scale,
        x + 40 * scale,
        y - 12 * scale,
        fill="#78A92D",
        outline=""
    )

    # Grapes
    positions = [
        (-15, 0), (5, 0), (25, 0),
        (-25, 20), (-5, 20), (15, 20),
        (-15, 40), (5, 40),
        (-5, 60)
    ]

    for gx, gy in positions:
        canvas.create_oval(
            x + gx * scale - 12 * scale,
            y + gy * scale - 12 * scale,
            x + gx * scale + 12 * scale,
            y + gy * scale + 12 * scale,
            fill=grape_color,
            outline="#310027",
            width=1
        )


# ============================================================
# HEADER
# ============================================================

header = tk.Canvas(
    root,
    height=175,
    bg=DARK_BURGUNDY,
    highlightthickness=0
)
header.pack(fill="x")

header.create_rectangle(
    0, 0, 1280, 175,
    fill=BURGUNDY,
    outline=""
)

# Decorative landscape on the right.
header.create_rectangle(
    1000, 0, 1280, 175,
    fill="#42202C",
    outline=""
)

header.create_polygon(
    1000, 175,
    1050, 115,
    1110, 145,
    1170, 85,
    1280, 130,
    1280, 175,
    fill="#60752D",
    outline=""
)

header.create_polygon(
    1050, 175,
    1120, 120,
    1190, 155,
    1240, 95,
    1280, 115,
    1280, 175,
    fill="#87963A",
    outline=""
)

# Decorative wine glass.
header.create_oval(
    65, 15, 145, 100,
    outline="#F5D9E4",
    width=4
)
header.create_polygon(
    65, 55, 145, 55, 125, 95, 85, 95,
    fill="#74002B",
    outline=""
)
header.create_line(105, 95, 105, 140, fill="#F5D9E4", width=4)
header.create_line(75, 140, 135, 140, fill="#F5D9E4", width=4)

draw_grapes(header, 35, 125, 0.85)

header.create_text(
    650, 65,
    text="WINE QUALITY PREDICTION",
    fill=WHITE,
    font=("Georgia",  thirty :=  thirty if False else  thirty if False else  thirty if False else  thirty if False else 30, "bold")
)

header.create_text(
    650, 118,
    text="Machine Learning Based Prediction System",
    fill=WHITE,
    font=("Arial", 19, "bold italic")
)

header.create_line(280, 145, 410, 145, fill=WHITE, width=2)
header.create_line(890, 145, 1020, 145, fill=WHITE, width=2)


# ============================================================
# SECTION TITLE
# ============================================================

section = tk.Frame(root, bg=BG)
section.pack(fill="x", padx=18, pady=(12, 5))

section_title = tk.Label(
    section,
    text="  🍇   Adjust Wine Characteristics",
    bg=BURGUNDY,
    fg=WHITE,
    font=("Arial", 18, "bold"),
    padx=22,
    pady=10
)
section_title.pack(anchor="w")


# ============================================================
# SCROLLABLE SLIDER AREA
# ============================================================

main_area = tk.Frame(root, bg=BG)
main_area.pack(fill="both", expand=True, padx=18, pady=3)

canvas = tk.Canvas(
    main_area,
    bg=BG,
    highlightthickness=0
)

scrollbar = ttk.Scrollbar(
    main_area,
    orient="vertical",
    command=canvas.yview
)

canvas.configure(yscrollcommand=scrollbar.set)

scrollbar.pack(side="right", fill="y")
canvas.pack(side="left", fill="both", expand=True)

slider_container = tk.Frame(canvas, bg=BG)

canvas_window = canvas.create_window(
    (0, 0),
    window=slider_container,
    anchor="nw"
)


def update_scroll_region(event=None):
    canvas.configure(scrollregion=canvas.bbox("all"))


def update_container_width(event):
    canvas.itemconfigure(
        canvas_window,
        width=event.width
    )


slider_container.bind(
    "<Configure>",
    update_scroll_region
)

canvas.bind(
    "<Configure>",
    update_container_width
)


# ============================================================
# MOUSE AND TOUCHPAD SCROLLING
# ============================================================

def mouse_wheel(event):
    pointer = root.winfo_pointerxy()
    widget = root.winfo_containing(pointer[0], pointer[1])

    # Scroll only when the pointer is over the input area.
    if widget is None:
        return

    current = widget

    while current is not None:
        if current == canvas or current == slider_container:
            if event.delta:
                canvas.yview_scroll(
                    -1 if event.delta > 0 else 1,
                    "units"
                )
            return
        try:
            current = current.master
        except AttributeError:
            break


def mouse_wheel_linux(event):
    if event.num == 4:
        canvas.yview_scroll(-1, "units")
    elif event.num == 5:
        canvas.yview_scroll(1, "units")


root.bind_all("<MouseWheel>", mouse_wheel)
root.bind_all("<Button-4>", mouse_wheel_linux)
root.bind_all("<Button-5>", mouse_wheel_linux)


# ============================================================
# SLIDER CARDS
# ============================================================

sliders = {}
value_labels = {}

for index, feature in enumerate(FEATURES):

    row = index // 2
    column = index % 2

    card = tk.Frame(
        slider_container,
        bg=WHITE,
        highlightbackground="#D6D8E2",
        highlightthickness=1,
        bd=0
    )

    card.grid(
        row=row,
        column=column,
        sticky="nsew",
        padx=6,
        pady=5,
        ipady=7
    )

    slider_container.grid_columnconfigure(
        column,
        weight=1,
        uniform="cards"
    )

    # Icon
    icon_label = tk.Label(
        card,
        text=FEATURE_ICONS[feature],
        font=("Arial", 25, "bold"),
        bg=WHITE,
        fg=NAVY,
        width=3
    )
    icon_label.grid(
        row=0,
        column=0,
        rowspan=3,
        padx=(10, 2),
        sticky="w"
    )

    # Feature name
    label_text = FEATURE_LABELS[feature]

    if feature == "color":
        label_text = "Wine Color\n(0 = Red, 1 = White)"

    name_label = tk.Label(
        card,
        text=label_text,
        font=("Arial", 12, "bold"),
        bg=WHITE,
        fg=NAVY,
        justify="left",
        anchor="w"
    )

    name_label.grid(
        row=0,
        column=1,
        sticky="w",
        padx=5,
        pady=(7, 0)
    )

    # Current value
    value_var = tk.StringVar()

    if feature == "color":
        value_var.set("0.00")
    else:
        value_var.set(f"{DEFAULTS[feature]:.2f}")

    value_label = tk.Label(
        card,
        textvariable=value_var,
        bg=LIGHT_PINK,
        fg=DARK_BURGUNDY,
        font=("Arial", 10, "bold"),
        padx=7,
        pady=3
    )

    value_label.grid(
        row=0,
        column=2,
        sticky="e",
        padx=12
    )

    value_labels[feature] = value_var

    minimum, maximum = RANGES[feature]

    # Slider callback
    def update_value(value, selected_feature=feature):
        number = float(value)

        if selected_feature == "color":
            number = int(round(number))
            value_labels[selected_feature].set(
                "0.00" if number == 0 else "1.00"
            )
        else:
            value_labels[selected_feature].set(
                f"{number:.2f}"
            )

    # Slider
    slider = tk.Scale(
        card,
        from_=minimum,
        to=maximum,
        orient="horizontal",
        showvalue=False,
        resolution=1 if feature == "color" else (
            0.01 if feature not in ["density"] else 0.00001
        ),
        length=300,
        width=10,
        sliderlength=23,
        bg=WHITE,
        fg=NAVY,
        troughcolor=GREY,
        activebackground=PINK,
        highlightthickness=0,
        bd=0,
        sliderrelief="flat",
        command=update_value
    )

    slider.set(DEFAULTS[feature])

    slider.grid(
        row=1,
        column=1,
        columnspan=2,
        sticky="ew",
        padx=(5, 12),
        pady=(0, 0)
    )

    sliders[feature] = slider

    # Minimum and maximum labels
    min_text = f"{minimum:.2f}"
    max_text = f"{maximum:.2f}"

    if feature == "color":
        min_text = "0.00"
        max_text = "1.00"

    range_frame = tk.Frame(card, bg=WHITE)
    range_frame.grid(
        row=2,
        column=1,
        columnspan=2,
        sticky="ew",
        padx=(5, 12),
        pady=(0, 5)
    )

    range_frame.grid_columnconfigure(0, weight=1)
    range_frame.grid_columnconfigure(1, weight=1)

    tk.Label(
        range_frame,
        text=min_text,
        font=("Arial", 9),
        bg=WHITE,
        fg=NAVY
    ).grid(row=0, column=0, sticky="w")

    tk.Label(
        range_frame,
        text=max_text,
        font=("Arial", 9),
        bg=WHITE,
        fg=NAVY
    ).grid(row=0, column=1, sticky="e")


# ============================================================
# PREDICTION AND RESET FUNCTIONS
# ============================================================

def predict_quality():

    try:
        input_values = {}

        for feature in FEATURES:

            value = float(sliders[feature].get())

            if not math.isfinite(value):
                raise ValueError(
                    f"Invalid value for {FEATURE_LABELS[feature]}"
                )

            if feature == "color":
                value = int(round(value))

            input_values[feature] = value

        # Build input in the model's training column order.
        input_data = pd.DataFrame(
            [[input_values[f] for f in MODEL_FEATURES]],
            columns=MODEL_FEATURES
        )

        prediction = float(model.predict(input_data)[0])

        if not math.isfinite(prediction):
            raise ValueError("The model returned an invalid prediction.")

        # Quality is a predicted regression value.
        prediction_text = f"{prediction:.2f}"

        result_number.config(
            text=prediction_text,
            fg=BURGUNDY
        )

        result_description.config(
            text="Predicted wine quality score",
            fg=NAVY
        )

    except Exception as error:
        messagebox.showerror(
            "Prediction Error",
            str(error)
        )


def reset_values():

    for feature in FEATURES:
        sliders[feature].set(DEFAULTS[feature])

    result_number.config(
        text="--",
        fg=DARK_BURGUNDY
    )

    result_description.config(
        text="Adjust the sliders and click Predict",
        fg=NAVY
    )


# ============================================================
# BOTTOM CONTROL AREA
# ============================================================

bottom = tk.Frame(root, bg=BG)
bottom.pack(fill="x", padx=30, pady=(10, 15))

bottom.grid_columnconfigure(0, weight=3)
bottom.grid_columnconfigure(1, weight=2)
bottom.grid_columnconfigure(2, weight=4)

# Predict button
predict_button = tk.Button(
    bottom,
    text="📈   PREDICT QUALITY",
    font=("Arial", 16, "bold"),
    bg=BURGUNDY,
    fg=WHITE,
    activebackground=DARK_BURGUNDY,
    activeforeground=WHITE,
    relief="flat",
    cursor="hand2",
    command=predict_quality,
    padx=15,
    pady=20
)

predict_button.grid(
    row=0,
    column=0,
    sticky="ew",
    padx=(0, 15),
    ipady=3
)

# Reset button
reset_button = tk.Button(
    bottom,
    text="⟳   RESET",
    font=("Arial", 15, "bold"),
    bg="#D9DCE8",
    fg=NAVY,
    activebackground="#C7CAD7",
    relief="flat",
    cursor="hand2",
    command=reset_values,
    padx=15,
    pady=20
)

reset_button.grid(
    row=0,
    column=1,
    sticky="ew",
    padx=(0, 25),
    ipady=3
)

# Prediction result card
result_card = tk.Frame(
    bottom,
    bg=LIGHT_PINK,
    highlightbackground="#E9B8C9",
    highlightthickness=1
)

result_card.grid(
    row=0,
    column=2,
    sticky="ew",
    ipady=8
)

result_card.grid_columnconfigure(0, weight=1)

tk.Label(
    result_card,
    text="🏆   PREDICTED WINE QUALITY",
    font=("Arial", 15, "bold"),
    bg=LIGHT_PINK,
    fg=DARK_BURGUNDY
).grid(
    row=0,
    column=0,
    pady=(8, 0)
)

result_number = tk.Label(
    result_card,
    text="--",
    font=("Arial", 28, "bold"),
    bg=LIGHT_PINK,
    fg=DARK_BURGUNDY
)

result_number.grid(
    row=1,
    column=0,
    pady=0
)

result_description = tk.Label(
    result_card,
    text="Adjust the sliders and click Predict",
    font=("Arial", 10, "italic"),
    bg=LIGHT_PINK,
    fg=NAVY
)

result_description.grid(
    row=2,
    column=0,
    pady=(0, 8)
)


# ============================================================
# FOOTER
# ============================================================

footer = tk.Canvas(
    root,
    height=65,
    bg=DARK_BURGUNDY,
    highlightthickness=0
)

footer.pack(fill="x", side="bottom")

footer.create_rectangle(
    0, 0, 1280, 65,
    fill=DARK_BURGUNDY,
    outline=""
)

draw_grapes(footer, 25, 5, 0.45)

footer.create_text(
    650, 34,
    text="🍇   Wine Quality Prediction | Random Forest Regression",
    fill="#F6D9E5",
    font=("Arial", 12)
)


# ============================================================
# START APPLICATION
# ============================================================

root.mainloop()