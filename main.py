
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# 1. Load cleaned dataset
df = pd.read_csv("cleaned_wine_quality.csv")

# 2. Separate input and target
X = df.drop("quality", axis=1)
y = df["quality"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# 4. Create Linear Regression model
model = make_pipeline(
    StandardScaler(),
    LinearRegression()
)

# 5. Train the model
model.fit(X_train, y_train)

print("--- LINEAR REGRESSION TRAINING ---")
print("Model trained successfully!")

# 6. Predict quality using testing data
predictions = model.predict(X_test)

# 7. Display sample predictions
print("\n--- SAMPLE PREDICTIONS ---")

results = pd.DataFrame({
    "Actual Quality": y_test.iloc[:10].values,
    "Predicted Quality": predictions[:10].round(2)
})

print(results)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))
