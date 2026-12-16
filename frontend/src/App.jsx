
import { useEffect, useState } from "react";
import {
  Wine,
  RotateCcw,
  Sparkles,
  FlaskConical,
  Droplets,
  Activity,
  LoaderCircle,
  CheckCircle2,
  AlertCircle,
  Grape,
} from "lucide-react";
import "./App.css";

const API_URL = "http://127.0.0.1:5000";

const featureInfo = {
  fixed_acidity: {
    label: "Fixed Acidity",
    description: "Wine's non-volatile acids",
    icon: FlaskConical,
  },
  volatile_acidity: {
    label: "Volatile Acidity",
    description: "Acetic acid level",
    icon: Activity,
  },
  citric_acid: {
    label: "Citric Acid",
    description: "Freshness and flavor",
    icon: Droplets,
  },
  residual_sugar: {
    label: "Residual Sugar",
    description: "Remaining natural sugar",
    icon: Sparkles,
  },
  chlorides: {
    label: "Chlorides",
    description: "Salt concentration",
    icon: FlaskConical,
  },
  free_sulfur_dioxide: {
    label: "Free Sulfur Dioxide",
    description: "Free SO₂ concentration",
    icon: Activity,
  },
  total_sulfur_dioxide: {
    label: "Total Sulfur Dioxide",
    description: "Total SO₂ concentration",
    icon: Activity,
  },
  density: {
    label: "Density",
    description: "Wine density",
    icon: Droplets,
  },
  pH: {
    label: "pH Level",
    description: "Acidity or alkalinity",
    icon: FlaskConical,
  },
  sulphates: {
    label: "Sulphates",
    description: "Sulphate concentration",
    icon: Sparkles,
  },
  alcohol: {
    label: "Alcohol",
    description: "Alcohol percentage",
    icon: Wine,
  },
};

function App() {
  const [features, setFeatures] = useState({});
  const [values, setValues] = useState({});
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loadingFeatures, setLoadingFeatures] = useState(true);
  const [predicting, setPredicting] = useState(false);

  // Wine type controls the website theme and background.
  const isWhiteWine = Number(values.color) === 1;

  const wineTheme = isWhiteWine ? "white-theme" : "red-theme";

  useEffect(() => {
    async function loadFeatures() {
      try {
        const response = await fetch(`${API_URL}/api/features`);
        const data = await response.json();

        if (!response.ok || !data.success) {
          throw new Error(data.error || "Could not load input ranges.");
        }

        const ranges = data.features || {};
        const initialValues = {};

        Object.entries(ranges).forEach(([key, range]) => {
          if (key === "color") {
            initialValues[key] = 0;
          } else {
            initialValues[key] = Number(
              ((Number(range.min) + Number(range.max)) / 2).toFixed(3)
            );
          }
        });

        setFeatures(ranges);
        setValues(initialValues);
      } catch (err) {
        setError(
          "Unable to connect to the prediction server. Make sure the Flask backend is running on port 5000."
        );
      } finally {
        setLoadingFeatures(false);
      }
    }

    loadFeatures();
  }, []);

  function updateValue(key, value) {
    setValues((previous) => ({
      ...previous,
      [key]: value,
    }));

    setResult(null);
    setError("");
  }

  function resetForm() {
    const resetValues = {};

    Object.entries(features).forEach(([key, range]) => {
      resetValues[key] =
        key === "color"
          ? 0
          : Number(
              ((Number(range.min) + Number(range.max)) / 2).toFixed(3)
            );
    });

    setValues(resetValues);
    setResult(null);
    setError("");
  }

  async function handlePredict(event) {
    event.preventDefault();
    setError("");
    setResult(null);
    setPredicting(true);

    try {
      const payload = {};

      Object.entries(values).forEach(([key, value]) => {
        payload[key] = Number(value);
      });

      const response = await fetch(`${API_URL}/api/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(payload),
      });

      const data = await response.json();

      if (!response.ok || !data.success) {
        throw new Error(data.error || "Prediction failed.");
      }

      setResult(data.predicted_quality);
    } catch (err) {
      setError(err.message || "Something went wrong. Please try again.");
    } finally {
      setPredicting(false);
    }
  }

  function formatRange(value) {
    return Number(value).toFixed(2);
  }

  if (loadingFeatures) {
    return (
      <main className="loading-screen">
        <div className="loading-content">
          <Wine size={48} />
          <LoaderCircle className="loading-spinner" size={28} />
          <h2>Preparing WineSense</h2>
          <p>Connecting to the wine quality prediction model...</p>
        </div>
      </main>
    );
  }

  return (
    <main className={`wine-page ${wineTheme}`}>
      <div className="background-overlay" />

      <div className="ambient-light ambient-one" />
      <div className="ambient-light ambient-two" />

      <div className="grape-decoration grape-one">
        {Array.from({ length: 9 }).map((_, index) => (
          <span key={index} />
        ))}
      </div>

      <div className="grape-decoration grape-two">
        {Array.from({ length: 7 }).map((_, index) => (
          <span key={index} />
        ))}
      </div>

      <div className="wine-layout">
        <header className="topbar">
          <a className="brand" href="#home">
            <span className="brand-icon">
              <Wine size={25} />
            </span>
            <span>
              <strong>WineSense</strong>
              <small>QUALITY INTELLIGENCE</small>
            </span>
          </a>

          <div className="topbar-status">
            <span className="status-dot" />
            AI PREDICTION SYSTEM
          </div>
        </header>

        <section className="hero-section" id="home">
          <div className="hero-copy">
            <div className="eyebrow">
              <Sparkles size={15} />
              INTELLIGENT WINE ANALYSIS
            </div>

            <h1>
              Discover the
              <br />
              <span>Quality Within.</span>
            </h1>

            <p>
              Explore the science behind every bottle. Enter the wine's
              chemical properties and let our machine learning model estimate
              its quality.
            </p>

            <div className="hero-points">
              <span>
                <CheckCircle2 size={16} /> 12 Wine Features
              </span>
              <span>
                <CheckCircle2 size={16} /> Random Forest Model
              </span>
            </div>

            <div className="hero-note">
              <Grape size={19} />
              <span>Where chemistry meets craftsmanship.</span>
            </div>
          </div>

          <div className="form-card">
            <div className="form-heading">
              <div>
                <span className="section-kicker">WINE ANALYSIS</span>
                <h2>Enter Wine Details</h2>
                <p>Provide the chemical measurements below.</p>
              </div>

              <div className="form-heading-icon">
                <FlaskConical size={25} />
              </div>
            </div>

            <form onSubmit={handlePredict}>
              <div className="wine-type-section">
                <label className="field-label">WINE TYPE</label>

                <div className="wine-type-options">
                  <button
                    type="button"
                    className={`wine-type-button ${
                      !isWhiteWine ? "selected red-selected" : ""
                    }`}
                    onClick={() => updateValue("color", 0)}
                    aria-pressed={!isWhiteWine}
                  >
                    <span className="wine-type-symbol red-wine" />
                    Red Wine
                    {!isWhiteWine && <CheckCircle2 size={16} />}
                  </button>

                  <button
                    type="button"
                    className={`wine-type-button ${
                      isWhiteWine ? "selected white-selected" : ""
                    }`}
                    onClick={() => updateValue("color", 1)}
                    aria-pressed={isWhiteWine}
                  >
                    <span className="wine-type-symbol white-wine" />
                    White Wine
                    {isWhiteWine && <CheckCircle2 size={16} />}
                  </button>
                </div>
              </div>

              <div className="input-grid">
                {Object.entries(featureInfo).map(([key, info], index) => {
                  const range = features[key];

                  if (!range || values[key] === undefined) return null;

                  const Icon = info.icon;
                  const minimum = Number(range.min);
                  const maximum = Number(range.max);
                  const step =
                    key === "pH" ? 0.01 : Number(range.step || 0.01);

                  return (
                    <div className="input-card" key={key}>
                      <div className="input-label-row">
                        <label htmlFor={key}>
                          <span className="input-icon">
                            <Icon size={15} />
                          </span>
                          {info.label}
                        </label>

                        <span className="input-number">{index + 1}</span>
                      </div>

                      <p className="input-description">
                        {info.description}
                      </p>

                      <input
                        id={key}
                        className="number-input"
                        type="number"
                        min={minimum}
                        max={maximum}
                        step={step}
                        value={values[key]}
                        onChange={(event) =>
                          updateValue(key, event.target.value)
                        }
                        required
                      />

                      <input
                        className="range-input"
                        type="range"
                        min={minimum}
                        max={maximum}
                        step={step}
                        value={values[key]}
                        onChange={(event) =>
                          updateValue(key, event.target.value)
                        }
                        aria-label={`${info.label} slider`}
                      />

                      <div className="range-labels">
                        <span>{formatRange(minimum)}</span>
                        <span>{formatRange(maximum)}</span>
                      </div>
                    </div>
                  );
                })}
              </div>

              {error && (
                <div className="message error-message">
                  <AlertCircle size={18} />
                  <span>{error}</span>
                </div>
              )}

              {result !== null && (
                <div className="result-panel">
                  <div className="result-icon">
                    <Wine size={26} />
                  </div>

                  <div className="result-copy">
                    <span className="section-kicker">
                      PREDICTED WINE QUALITY
                    </span>
                    <strong>
                      {Number(result).toFixed(2)} <small>/ 10</small>
                    </strong>
                    <p>
                      Estimated by your trained Random Forest model.
                    </p>
                  </div>

                  <Sparkles className="result-sparkle" size={23} />
                </div>
              )}

              <div className="form-actions">
                <button
                  className="reset-button"
                  type="button"
                  onClick={resetForm}
                  disabled={predicting}
                >
                  <RotateCcw size={17} />
                  Reset
                </button>

                <button
                  className="predict-button"
                  type="submit"
                  disabled={predicting}
                >
                  {predicting ? (
                    <>
                      <LoaderCircle
                        className="button-spinner"
                        size={18}
                      />
                      Analyzing...
                    </>
                  ) : (
                    <>
                      <Sparkles size={18} />
                      Predict Quality
                    </>
                  )}
                </button>
              </div>
            </form>

            <div className="card-footer">
              <span>
                <span className="footer-dot" /> Model connected through Flask
                API
              </span>
              <span>WineSense AI</span>
            </div>
          </div>
        </section>

        <footer className="page-footer">
          <span>WINE SENSE · QUALITY INTELLIGENCE</span>
          <span>
            Machine learning estimate · Not a laboratory measurement
          </span>
        </footer>
      </div>
    </main>
  );
}

export default App;