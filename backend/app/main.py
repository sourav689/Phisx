"""FastAPI entry point:  uvicorn app.main:app --reload --host 127.0.0.1 --port 8000"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.config import settings
from app.ml.prediction import get_service

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("phishx")


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load saved models if present. Models are NEVER retrained on startup.
    if get_service().reload():
        logger.info("Trained model artifacts loaded.")
    else:
        logger.warning("No trained models found. Run `python backend/train.py` or use the Training page.")
    yield


app = FastAPI(title="PHISH-X API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=False,
                   allow_methods=["*"], allow_headers=["*"])
app.include_router(router)


@app.exception_handler(RequestValidationError)
async def validation_handler(_: Request, exc: RequestValidationError):
    errors = [f"{'.'.join(str(p) for p in e['loc'] if p != 'body')}: {e['msg']}" for e in exc.errors()[:10]]
    return JSONResponse(status_code=422, content={"detail": {"message": "Invalid request.", "errors": errors}})


@app.exception_handler(Exception)
async def unhandled_handler(_: Request, exc: Exception):
    logger.exception("Unhandled error: %s", exc)
    return JSONResponse(status_code=500, content={"detail": {"message": "Internal server error.", "errors": []}})
