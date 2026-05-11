from pydantic import BaseModel


class PredictRequest(BaseModel):
    text: str


class PredictResponse(BaseModel):
    prediction: str
    confidence: float
    raw_label: int
    model: str
    evidence_terms: list[str]


class LiveArticle(BaseModel):
    title: str
    summary: str
    source: str
    published: str
    link: str
    prediction: str
    confidence: float
    evidence_terms: list[str]


class LiveNewsResponse(BaseModel):
    updated_at: str
    articles: list[LiveArticle]


class HealthResponse(BaseModel):
    status: str


class MetricsResponse(BaseModel):
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
