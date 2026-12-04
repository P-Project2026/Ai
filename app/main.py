import logging
import threading
from contextlib import asynccontextmanager
from typing import Optional

import torch
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

from app.pipeline import RecipeRecommendationPipeline
from app.schemas import RecommendRequest, RecommendResponse

load_dotenv()  # Ai/.env 파일에서 GEMINI_API_KEY 자동 로드
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
torch.set_num_threads(2)

pipeline: Optional[RecipeRecommendationPipeline] = None
inference_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    pipeline = RecipeRecommendationPipeline(artifacts_dir="artifacts")
    yield
    pipeline = None


app = FastAPI(
    title="Fridge Recipe AI Server",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check():
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    return {
        "status": "ok",
        "recipe_count": len(pipeline.recipes),
        "device": pipeline.reranker.device,
    }


@app.post("/recommend", response_model=RecommendResponse)
def recommend_recipes(req: RecommendRequest):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    fridge_dicts = [item.model_dump() for item in req.user_fridge]
    with inference_lock:
        return pipeline.recommend(
            user_query=req.user_query,
            user_fridge=fridge_dicts,
            candidate_k=req.candidate_k,
            top_n=req.top_n,
        )