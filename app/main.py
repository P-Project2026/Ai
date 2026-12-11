import logging
import threading
from contextlib import asynccontextmanager
from typing import List, Optional

import torch
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile

from app.pipeline import RecipeRecommendationPipeline
from app.recipe_parser import RecipeImportParser
from app.schemas import (
    RecipeParseResponse,
    RecipeParseUrlRequest,
    RecommendRequest,
    RecommendResponse,
)

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
torch.set_num_threads(2)

pipeline: Optional[RecipeRecommendationPipeline] = None
recipe_importer: Optional[RecipeImportParser] = None
inference_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline, recipe_importer
    pipeline = RecipeRecommendationPipeline(artifacts_dir="artifacts")
    recipe_importer = RecipeImportParser(
        master_names=pipeline.master_names,
        seasoning_set=pipeline.seasoning_set,
        master_units=pipeline.master_units,
        conversion_rules=pipeline.conversion_rules,
    )
    yield
    pipeline = None
    recipe_importer = None


app = FastAPI(
    title="Fridge Recipe AI Server",
    version="1.1.0",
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


@app.post("/recipe/parse-url", response_model=RecipeParseResponse)
def parse_recipe_from_url(req: RecipeParseUrlRequest):
    if recipe_importer is None:
        raise HTTPException(status_code=503, detail="Recipe importer not initialized")
    try:
        return recipe_importer.parse_url(url=req.url)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.post("/recipe/parse-image", response_model=RecipeParseResponse)
async def parse_recipe_from_image(
    images: List[UploadFile] = File(..., description="레시피 화면 캡처 이미지 (1~5장)"),
):
    if recipe_importer is None:
        raise HTTPException(status_code=503, detail="Recipe importer not initialized")

    image_payloads = []
    for f in images:
        raw_bytes = await f.read()
        content_type = (f.content_type or "image/jpeg").lower()
        image_payloads.append((raw_bytes, content_type))

    try:
        return recipe_importer.parse_images(image_files=image_payloads)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))