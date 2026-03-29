"""Constantes e configurações centralizadas."""

import os
from pathlib import Path

# Diretórios
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "bank_marketing_model.joblib"

# Variável de ambiente opcional para testes ou deploy
MODEL_PATH = Path(os.environ.get("BANK_MODEL_PATH", str(DEFAULT_MODEL_PATH)))

# Versão exposta na API (pode coincidir com artefato)
API_VERSION = "1.0.0"

# Metadados padrão quando o artefato não expõe versão
FALLBACK_MODEL_VERSION = "unknown"

# RandomForest
RANDOM_STATE = 42
RF_N_ESTIMATORS = 200
RF_MAX_DEPTH = None
RF_MIN_SAMPLES_LEAF = 2

# Split
TEST_SIZE = 0.2

# Valores categóricos válidos (UCI Bank Marketing + cobertura do dataset)
JOB_VALUES = (
    "admin.",
    "unknown",
    "unemployed",
    "management",
    "housemaid",
    "entrepreneur",
    "student",
    "blue-collar",
    "self-employed",
    "retired",
    "technician",
    "services",
)

MARITAL_VALUES = ("married", "divorced", "single")

EDUCATION_VALUES = ("unknown", "secondary", "primary", "tertiary")

DEFAULT_VALUES = ("yes", "no")

HOUSING_VALUES = ("yes", "no")
LOAN_VALUES = ("yes", "no")

CONTACT_VALUES = ("unknown", "telephone", "cellular")

MONTH_VALUES = (
    "jan",
    "feb",
    "mar",
    "apr",
    "may",
    "jun",
    "jul",
    "aug",
    "sep",
    "oct",
    "nov",
    "dec",
)

POUTCOME_VALUES = ("unknown", "other", "failure", "success")

# Limites numéricos (treino / UCI)
AGE_MIN, AGE_MAX = 18, 95
BALANCE_MIN, BALANCE_MAX = -10000, 120000
DAY_MIN, DAY_MAX = 1, 31
DURATION_MIN, DURATION_MAX = 0, 5000
CAMPAIGN_MIN, CAMPAIGN_MAX = 1, 100
PDAYS_MIN, PDAYS_MAX = -1, 1000
PREVIOUS_MIN, PREVIOUS_MAX = 0, 300

# Ordem das colunas no DataFrame (treino e inferência)
FEATURE_COLUMNS = [
    "age",
    "job",
    "marital",
    "education",
    "default",
    "balance",
    "housing",
    "loan",
    "contact",
    "day",
    "month",
    "duration",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
]

NUMERIC_FEATURES = [
    "age",
    "balance",
    "day",
    "duration",
    "campaign",
    "pdays",
    "previous",
]

CATEGORICAL_FEATURES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome",
]
