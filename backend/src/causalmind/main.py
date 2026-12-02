from contextlib import asynccontextmanager  
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from causalmind.api import router as inference_router
from causalmind.config import settings

from causalmind.model_loader import create_inference_engine
from causalmind.api import register_inference_engine

@asynccontextmanager
async def lifespan(app: FastAPI):
    engine = create_inference_engine(
        machine_id="machine-001",
        run_id="run-001",
    )

    register_inference_engine(app, engine)

    yield

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "CausalMind investigates industrial machine failures using "
        "sensor analysis, causal reasoning, and counterfactual simulation."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(inference_router)



@app.get("/", tags=["System"])
def root() -> dict[str, str]:
    return {
        "application": settings.app_name,
        "version": settings.app_version,
        "status": "running",
    }


@app.get("/health", tags=["System"])
def health_check() -> dict[str, str]:
    return {
        "status": "healthy",
        "application": settings.app_name,
    }
