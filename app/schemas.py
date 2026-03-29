"""Contratos de entrada e saída da API (Pydantic v2)."""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from app import config as cfg


class JobEnum(str, Enum):
    ADMIN = "admin."
    UNKNOWN = "unknown"
    UNEMPLOYED = "unemployed"
    MANAGEMENT = "management"
    HOUSEMAID = "housemaid"
    ENTREPRENEUR = "entrepreneur"
    STUDENT = "student"
    BLUE_COLLAR = "blue-collar"
    SELF_EMPLOYED = "self-employed"
    RETIRED = "retired"
    TECHNICIAN = "technician"
    SERVICES = "services"


class MaritalEnum(str, Enum):
    MARRIED = "married"
    DIVORCED = "divorced"
    SINGLE = "single"


class EducationEnum(str, Enum):
    UNKNOWN = "unknown"
    SECONDARY = "secondary"
    PRIMARY = "primary"
    TERTIARY = "tertiary"


class YesNoEnum(str, Enum):
    YES = "yes"
    NO = "no"


class ContactEnum(str, Enum):
    UNKNOWN = "unknown"
    TELEPHONE = "telephone"
    CELLULAR = "cellular"


class MonthEnum(str, Enum):
    JAN = "jan"
    FEB = "feb"
    MAR = "mar"
    APR = "apr"
    MAY = "may"
    JUN = "jun"
    JUL = "jul"
    AUG = "aug"
    SEP = "sep"
    OCT = "oct"
    NOV = "nov"
    DEC = "dec"


class PoutcomeEnum(str, Enum):
    UNKNOWN = "unknown"
    OTHER = "other"
    FAILURE = "failure"
    SUCCESS = "success"


class PredictRequest(BaseModel):
    """Payload de entrada para predição — campos extras são rejeitados."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, use_enum_values=True)

    age: int = Field(ge=cfg.AGE_MIN, le=cfg.AGE_MAX)
    job: JobEnum
    marital: MaritalEnum
    education: EducationEnum
    default: YesNoEnum
    balance: int = Field(ge=cfg.BALANCE_MIN, le=cfg.BALANCE_MAX)
    housing: YesNoEnum
    loan: YesNoEnum
    contact: ContactEnum
    day: int = Field(ge=cfg.DAY_MIN, le=cfg.DAY_MAX, description="Dia do mês do último contato")
    month: MonthEnum
    duration: int = Field(ge=cfg.DURATION_MIN, le=cfg.DURATION_MAX)
    campaign: int = Field(ge=cfg.CAMPAIGN_MIN, le=cfg.CAMPAIGN_MAX)
    pdays: int = Field(ge=cfg.PDAYS_MIN, le=cfg.PDAYS_MAX)
    previous: int = Field(ge=cfg.PREVIOUS_MIN, le=cfg.PREVIOUS_MAX)
    poutcome: PoutcomeEnum


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    model_loaded: bool
    model_version: str


class InfoResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    algorithm: str
    model_version: str
    feature_names: list[str]
    metrics: dict[str, float]
    target_classes: list[str]


class PredictResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subscribed: bool
    probability_subscribed: float = Field(ge=0.0, le=1.0)
    model_version: str
