
import { useEffect, useState } from "react";
import {
  Wine,
  FlaskConical,
  RotateCcw,
  Sparkles,
  LoaderCircle,
  AlertCircle,
  CheckCircle2,
} from "lucide-react";
import "./App.css";

const API_URL = "http://127.0.0.1:5000";

const LABELS = {
  fixed_acidity: "Fixed Acidity",
  volatile_acidity: "Volatile Acidity",
  citric_acid: "Citric Acid",
  residual_sugar: "Residual Sugar",
  chlorides: "Chlorides",
  free_sulfur_dioxide: "Free Sulfur Dioxide",
  total_sulfur_dioxide: "Total Sulfur Dioxide",
  density: "Density",
  pH: "pH Level",
  sulphates: "Sulphates",
  alcohol: "Alcohol",
  color: "Wine Color",
};

function App() {
  const [features, setFeatures] = useState({});
  const [values, setValues] = useState({});
  const [loading, setLoading] = useState(true);
  const [predicting, setPredicting] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  useEffect(() => {
    async function loadFeatures() {
      try {
        const response = await fetch(`${API_URL}/api/features`);
        const data = await response.json();

        if (!response.ok || !data.success) {
          throw new Error(data.error || "Could not load input ranges.");
        }

        setFeatures(data.features);

        const initialValues = {};

        Object.entries(data.features).forEach(([name, range]) => {
          initialValues[name] =
            name === "color"
              ? 0
              : Number(((range.min + range.max) / 2).toFixed(2));
        });

        setValues(initialValues);
      } catch (err) {
        setError(
          "Cannot connect to the backend. Make sure Flask is running on port 5000."
        );
      } finally {
        setLoading(false);
      }
    }

    loadFeatures();
  }, []);

  function handleChange(name, value) {
    setValues((previous) => ({
      ...previous,
      [name]: value,
    }));

    setResult(null);
    setError("");
  }

  function handleReset() {
    const initialValues = {};

    Object.entries(features).forEach(([name, range]) => {
      initialValues[name] =
        name === "color"
          ? 0
          : Number(((range.min + range.max) / 2).toFixed(2));
    });

    setValues(initialValues);
    setResult(null);
    setError("");
  }

  async function handlePredict(event) {
    event.preventDefault();

    setError("");
    setResult(null);

    for (const name of Object.keys(features)) {
      const value = Number(values[name]);

      if (!Number.isFinite(value)) {
        setError(`Please enter a valid value for ${LABELS[name] || name}.`);
        return;
      }
    }

    setPredicting(true);

    try {
      const response = await fetch(`${API_URL}/api/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(values),
      });

      const data = await response.json();

      if (!response.ok || !data.success) {
        throw new Error(data.error || "Prediction failed.");
      }

      setResult(data.predicted_quality);
    } catch (err) {
      setError(err.message || "Unable to get prediction.");
    } finally {
      setPredicting(false);
    }
  }

  if (loading) {
    return (
      <div className="loading-screen">
        <LoaderCircle className="spin" size={38} />
        <p>Loading wine prediction system...</p>
      </div>
    );
  }

  return (
    <main className="app">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">
            <Wine size={25} />
          </div>
          <div>
            <h2>WineSense</h2>
            <span>Wine Quality Prediction</span>
          </div>
        </div>

        <div className="status">
          <span className="status-dot"></span>
          Prediction System
        </div>
      </header>

      <section className="hero">
        <div className="hero-text">
          <span className="eyebrow">
            <Sparkles size={15} /> MACHINE LEARNING PROJECT
          </span>

          <h1>
            Discover Your Wine's
            <span> Quality</span>
          </h1>

          <p>
            Enter the chemical properties of your wine. Our Random Forest
            machine learning model will estimate its quality.
          </p>
        </div>

        <div className="hero-icon">
          <Wine size={100} strokeWidth={1.1} />
        </div>
      </section>

      <section className="content">
        <div className="form-heading">
          <div>
            <h2>Wine Properties</h2>
            <p>Enter all 12 features to predict wine quality.</p>
          </div>

          <span className="feature-count">
            {Object.keys(features).length} FEATURES
          </span>
        </div>

        <form onSubmit={handlePredict}>
          <div className="input-grid">
            {Object.entries(features).map(([name, range], index) => (
              <div className="input-card" key={name}>
                <div className="input-title">
                  <label htmlFor={name}>
                    <span className="input-number">
                      {String(index + 1).padStart(2, "0")}
                    </span>
                    {LABELS[name] || name}
                  </label>

                  {name !== "color" && (
                    <span className="range-label">
                      {range.min} – {range.max}
                    </span>
                  )}
                </div>

                {name === "color" ? (
                  <div className="color-options">
                    <button
                      type="button"
                      className={Number(values.color) === 0 ? "selected" : ""}
                      onClick={() => handleChange("color", 0)}
                    >
                      <span className="color-circle red"></span>
                      Red Wine
                    </button>

                    <button
                      type="button"
                      className={Number(values.color) === 1 ? "selected" : ""}
                      onClick={() => handleChange("color", 1)}
                    >
                      <span className="color-circle white"></span>
                      White Wine
                    </button>
                  </div>
                ) : (
                  <>
                    <input
                      id={name}
                      className="number-input"
                      type="number"
                      step={range.step}
                      min={range.min}
                      max={range.max}
                      value={values[name] ?? ""}
                      onChange={(event) =>
                        handleChange(name, event.target.value)
                      }
                      required
                    />

                    <input
                      className="range-input"
                      type="range"
                      min={range.min}
                      max={range.max}
                      step={range.step}
                      value={values[name] ?? range.min}
                      onChange={(event) =>
                        handleChange(name, event.target.value)
                      }
                    />
                  </>
                )}
              </div>
            ))}
          </div>

          {error && (
            <div className="error-message">
              <AlertCircle size={19} />
              {error}
            </div>
          )}

          <div className="form-actions">
            <button
              type="button"
              className="reset-button"
              onClick={handleReset}
            >
              <RotateCcw size={17} />
              Reset Values
            </button>

            <button
              type="submit"
              className="predict-button"
              disabled={predicting}
            >
              {predicting ? (
                <>
                  <LoaderCircle className="spin" size={19} />
                  Predicting...
                </>
              ) : (
                <>
                  <FlaskConical size={19} />
                  Predict Wine Quality
                </>
              )}
            </button>
          </div>
        </form>

        {result !== null && (
          <section className="result-card">
            <div className="result-icon">
              <CheckCircle2 size={30} />
            </div>

            <div>
              <span className="result-label">PREDICTION COMPLETE</span>
              <h2>{result} / 10</h2>
              <p>Estimated wine quality score</p>
            </div>
          </section>
        )}

        <p className="note">
          Note: Predictions are estimates from the trained Random Forest
          regression model and are limited by the dataset's training ranges.
        </p>
      </section>

      <footer>
        WineSense · Wine Quality Prediction · Machine Learning
      </footer>
    </main>
  );
}

export default App;
