"""FastAPI demo of the original six-feature milk-quality model."""
from pathlib import Path
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Literal
from model import FEATURES, train_demo, evaluate

ROOT = Path(__file__).resolve().parent
app = FastAPI(title='Milk Quality Predictor', description='Educational dataset classification demo.')
model = train_demo()
metrics = evaluate()
app.mount('/static', StaticFiles(directory=ROOT/'static'), name='static')

class MilkInput(BaseModel):
    Temperature: int = Field(ge=34, le=70)
    Fat: Literal[0,1]
    Odor: Literal[0,1]
    Taste: Literal[0,1]
    Turbidity: Literal[0,1]
    Colour: int = Field(ge=240, le=255)

@app.get('/', include_in_schema=False)
def home():
    return FileResponse(ROOT/'static'/'index.html')

@app.post('/predict')
def predict(data: MilkInput):
    row = data.model_dump()
    row['Temprature'] = row.pop('Temperature')
    frame = pd.DataFrame([row],columns=FEATURES)
    return {'prediction':str(model.predict(frame)[0])}

@app.get('/metrics')
def get_metrics():
    return metrics
