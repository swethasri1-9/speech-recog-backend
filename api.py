"""
api.py
------
FastAPI wrapper exposing `/api/predict` that accepts a single audio file
and returns JSON: {"label": "<emotion>"}.

Run locally:
    uvicorn api:app --reload --host 0.0.0.0 --port 8000
"""
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from inference_tf import predict

app = FastAPI(
    title="Speech-Emotion Recognition API",
    docs_url="/docs", redoc_url="/redoc"  # remove in prod if you like
)

# Allow all origins during development; tighten for production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST"],
    allow_headers=["*"],
)


@app.post("/api/predict")
async def predict_route(file: UploadFile = File(...)):
    if file.content_type not in ("audio/webm", "audio/ogg", "audio/wav", "audio/x-wav"):
        raise HTTPException(status_code=415, detail="Unsupported audio format")

    audio_bytes = await file.read()

    try:
        label = predict(audio_bytes)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

    return {"label": label}
