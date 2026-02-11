import os
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI,HTTPException
from keras.models import load_model
import numpy as np

from src.preprocess import clean_text
from src.api.schemas import SentimentRequest,SentimentResponse

load_dotenv()

Model_path=os.getenv("Model_path","models/sentiment_lstm.keras")

artifacts={}

@asynccontextmanager
async def lifespan(app:FastAPI):
    try:
        print(f"loading model from {Model_path}")
        artifacts["model"]=load_model(Model_path)
        print("api successfully initialized")

        yield
    except Exception as e:
        print(f"error loading model:{e}")
        raise e
    finally:
        artifacts.clear()

app=FastAPI(
    title="Real-time sentiment analysis",
    lifespan=lifespan
)

@app.get("/health")
def health_check():
    return {"status":"ready"}

@app.post("/predict",response_model=SentimentResponse)
async def predict(request:SentimentRequest):
    if "model" not in artifacts:
        raise HTTPException(status_code=503,detail="Model not loaded")
    
    cleaned_text=clean_text(request.text)

    input_data=np.array([cleaned_text],dtype=object)

    prediction=artifacts["model"].predict(input_data,verbose=0)[0][0]

    label="Positive" if prediction>0.5 else "Negative"

    confidence=float(prediction) if label=="Positive" else float(1-prediction)

    return SentimentResponse(
        text=request.text,
        sentiment=label,
        confidence=round(confidence,4)
    )
