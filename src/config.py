"""
Central configuration for the project.

Keeping paths, column names and default settings in one place means every
script (train.py, predict.py, app.py) uses exactly the same values.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# PROJECT_ROOT is the folder that contains app.py / train.py.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

DEFAULT_DATA_PATH = DATA_DIR / "Mall_Customers.csv"
MODEL_PATH = MODELS_DIR / "kmeans_model.joblib"
SCALER_PATH = MODELS_DIR / "scaler.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.joblib"

# ---------------------------------------------------------------------------
# Column names (exactly as they appear in the Kaggle CSV)
# ---------------------------------------------------------------------------
ID_COL = "CustomerID"
GENDER_COL = "Gender"
AGE_COL = "Age"
INCOME_COL = "Annual Income (k$)"
SPENDING_COL = "Spending Score (1-100)"

REQUIRED_COLUMNS = [ID_COL, GENDER_COL, AGE_COL, INCOME_COL, SPENDING_COL]

# Some copies of this dataset call the gender column "Genre".
# We rename these alternatives to the standard names on load.
COLUMN_ALIASES = {
    "Genre": GENDER_COL,
    "Annual Income": INCOME_COL,
    "Annual_Income_(k$)": INCOME_COL,
    "Spending Score": SPENDING_COL,
    "Spending_Score": SPENDING_COL,
}

# Features used for clustering. CustomerID is just an identifier and carries
# no information about behaviour, so it is deliberately NOT included.
FEATURE_COLUMNS = [AGE_COL, INCOME_COL, SPENDING_COL]

# Valid ranges used to clean data and validate user input.
VALID_RANGES = {
    AGE_COL: (18, 100),        # adult customers
    INCOME_COL: (0, 1000),     # thousands of dollars per year
    SPENDING_COL: (1, 100),    # score assigned by the mall
}

# ---------------------------------------------------------------------------
# Model settings
# ---------------------------------------------------------------------------
K_RANGE = range(2, 11)   # candidate cluster counts for Elbow / Silhouette
RANDOM_STATE = 42        # makes results reproducible
N_INIT = 10              # K-Means restarts; the best run is kept
