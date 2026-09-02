from pydantic import BaseModel

class Response_ID(BaseModel):
    id: int

class Response_ML(BaseModel):
    model_mae: float
    baseline_mae: float
    