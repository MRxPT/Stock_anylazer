from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import logging

from predictor import run_prediction

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="AI Stock Predictor API")

# Add CORS Middleware to allow requests from the React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify the allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictRequest(BaseModel):
    ticker: str
    days_history: int = 730

@app.post("/predict")
def predict_stock(req: PredictRequest):
    logger.info(f"Received prediction request for ticker: {req.ticker} with {req.days_history} days history")
    
    result = run_prediction(req.ticker, req.days_history)
    
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
        
    return result

@app.get("/health")
def health_check():
    return {"status": "ok"}

if __name__ == "__main__":
    logger.info("Starting FastAPI server on port 8000...")
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
