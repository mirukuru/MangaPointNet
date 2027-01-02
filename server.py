"""FastAPI HTTP inference service for MangaPointNet."""
import asyncio
import hmac
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import anyio
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from PIL import UnidentifiedImageError

from mangapointnet import MangaPointNetEngine

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(BASE_DIR / "models" / "manga_point_net.onnx")))
META_PATH = Path(os.getenv("META_PATH", str(BASE_DIR / "models" / "manga_point_net_meta.json")))
DEFAULT_MODE = os.getenv("DEFAULT_MODE", "high-recall")
ORT_THREADS = int(os.getenv("ORT_THREADS", "4"))
MAX_CONCURRENCY = max(1, int(os.getenv("MAX_CONCURRENCY", "2")))
MAX_IMAGE_MB = float(os.getenv("MAX_IMAGE_MB", "30"))
MAX_IMAGE_BYTES = int(MAX_IMAGE_MB * 1024 * 1024)
MAX_BATCH_FILES = 50
API_KEY = os.getenv("API_KEY", "").strip()

state = {
    "engine": None,
    "sem": None,
}


def verify_api_key(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
):
    if not API_KEY:
        return
    token = x_api_key
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if not token or not hmac.compare_digest(token, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state["engine"] = MangaPointNetEngine(
        model_path=MODEL_PATH,
        meta_path=META_PATH,
        intra_threads=ORT_THREADS,
    )
    state["sem"] = asyncio.Semaphore(MAX_CONCURRENCY)
    yield
    state["engine"] = None
    state["sem"] = None


app = FastAPI(
    title="MangaPointNet Auto-Label Service",
    version="0.4.0",
    lifespan=lifespan,
)


def _get_engine() -> MangaPointNetEngine:
    eng = state.get("engine")
    if eng is None:
        raise HTTPException(status_code=503, detail="Model engine not initialized")
    return eng


async def _run_inference(
    raw: bytes,
    filename: str,
    mode: str,
    thresh: Optional[float],
    thresh_out: Optional[float],
    same_suppress: Optional[float],
    inter_suppress: Optional[float],
) -> dict:
    if len(raw) == 0:
        raise HTTPException(status_code=400, detail=f"Empty file: {filename}")
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"File too large ({len(raw) / 1024 / 1024:.1f} MB > {MAX_IMAGE_MB:.1f} MB): {filename}",
        )

    engine = _get_engine()
    sem: asyncio.Semaphore = state["sem"]
    async with sem:
        try:
            result = await anyio.to_thread.run_sync(
                lambda: engine.predict_bytes(
                    raw,
                    mode=mode,
                    thresh=thresh,
                    thresh_out=thresh_out,
                    same_suppress_px=same_suppress,
                    inter_suppress_px=inter_suppress,
                )
            )
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image '{filename}': {exc}") from exc

    result["image"] = filename
    return result


@app.get("/health")
def health():
    engine = _get_engine()
    return {
        "status": "ok",
        "model": MODEL_PATH.name,
        "hybrid": engine.ctd_session is not None,
        "ocr": engine.use_ocr,
        "ocr_backend": engine.ocr_backend,
        "order_backend": engine.order_backend,
        "default_mode": DEFAULT_MODE,
        "providers": engine.providers,
        "meta": engine.meta,
    }


@app.post("/predict", dependencies=[Depends(verify_api_key)])
async def predict(
    file: UploadFile = File(...),
    mode: str = Query(default=DEFAULT_MODE, pattern="^(high-recall|balanced)$"),
    thresh: Optional[float] = Query(default=None, ge=0.01, le=0.99),
    thresh_out: Optional[float] = Query(default=None, ge=0.01, le=0.99),
    same_suppress: Optional[float] = Query(default=None, ge=0.5, le=20.0),
    inter_suppress: Optional[float] = Query(default=None, ge=0.5, le=20.0),
):
    raw = await file.read()
    return await _run_inference(
        raw=raw,
        filename=file.filename or "image.png",
        mode=mode,
        thresh=thresh,
        thresh_out=thresh_out,
        same_suppress=same_suppress,
        inter_suppress=inter_suppress,
    )


@app.post("/predict/batch", dependencies=[Depends(verify_api_key)])
async def predict_batch(
    files: List[UploadFile] = File(...),
    mode: str = Query(default=DEFAULT_MODE, pattern="^(high-recall|balanced)$"),
    thresh: Optional[float] = Query(default=None, ge=0.01, le=0.99),
    thresh_out: Optional[float] = Query(default=None, ge=0.01, le=0.99),
    same_suppress: Optional[float] = Query(default=None, ge=0.5, le=20.0),
    inter_suppress: Optional[float] = Query(default=None, ge=0.5, le=20.0),
):
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(status_code=400, detail=f"Too many files (max {MAX_BATCH_FILES})")
    results = []
    for f in files:
        raw = await f.read()
        res = await _run_inference(
            raw=raw,
            filename=f.filename or "image.png",
            mode=mode,
            thresh=thresh,
            thresh_out=thresh_out,
            same_suppress=same_suppress,
            inter_suppress=inter_suppress,
        )
        results.append(res)
    return {"count": len(results), "results": results}
