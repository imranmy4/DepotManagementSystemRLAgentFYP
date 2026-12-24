"""HTTP API of the depot system: orders, crane moves and the yard view."""
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.db.operations import OperationError
from app.routers import moves, orders, yard
from app.settings import DEPLOY_DIR


class UIFiles(StaticFiles):
    """Static files the browser checks for a newer version on every load, so a UI change shows
    without a hard refresh. Unchanged files are answered with an empty 304."""
    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


app = FastAPI(title="Container depot API")
app.include_router(orders.router)
app.include_router(moves.router)
app.include_router(yard.router)

@app.exception_handler(OperationError)
def operation_error(request: Request, exc: OperationError):
    """A request that breaks an order or yard rule: 409 with the reason."""
    return JSONResponse(status_code=409, content={"detail": str(exc)})

@app.get("/health")
def health():
    """Liveness check."""
    return {"status":"ok"}

# Operator web UI; mounted last so the API routes above take precedence over "/".
app.mount("/", UIFiles(directory=DEPLOY_DIR / "web", html=True), name="web")
