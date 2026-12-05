"""Local research HTTP API. Start with python -m src.web.serve.

Two halves.  The execution half (books, shadow ledgers, today's allocation) is read-only by
construction: nothing here can place an order or write a book.  The workbench half
(``src/web/workbench.py``: data display now, features / strategies / comparison next) may start
background jobs, and those jobs may only write data/, configs/features|strategies/,
reports/runs/backtests/ and .workbench/ (``src.workbench.paths``).
"""

import secrets
import sys
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from src.data.preprocess import ROOT


def create_app(root=ROOT, warm=False):
    root = Path(root).resolve()
    if warm:
        # The first catalog build reads ~500 snapshot manifests and the full-market panel; do it
        # while the person is still opening the browser, not on their first click.
        import threading
        from src.workbench import catalog, jobs
        threading.Thread(target=lambda: catalog.get(root), name="catalog-warmup", daemon=True).start()
        jobs.queue(root)
    token = secrets.token_urlsafe(32)

    app = FastAPI(title="A-share Execution Workbench", docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def local_security(request: Request, call_next):
        if request.url.hostname not in {"127.0.0.1", "localhost", "testserver"}:
            return JSONResponse({"error": "Untrusted Host"}, status_code=403)
        origin = request.headers.get("origin")
        expected = str(request.base_url).rstrip("/")
        if origin and origin != expected:
            return JSONResponse({"error": "Cross-origin requests are disabled"}, status_code=403)
        if request.method not in {"GET", "HEAD"} and not secrets.compare_digest(
                request.headers.get("x-csrf-token", ""), token):
            return JSONResponse({"error": "Invalid local session token"}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store" if request.url.path.startswith("/api") else "no-cache"
        return response

    @app.exception_handler(ValueError)
    async def invalid(request, error):
        return JSONResponse({"error": str(error)}, status_code=409)

    @app.exception_handler(PermissionError)
    async def forbidden(request, error):
        return JSONResponse({"error": str(error)}, status_code=409)

    @app.get("/api/session")
    def session():
        return dict(token=token)

    @app.get("/api/system")
    def system():
        return dict(interpreter=sys.executable, environment=Path(sys.prefix).name,
                    workspace=str(root), price_basis="hfq_research")

    @app.get("/api/overview")
    def overview():
        """Strategy performance, today's ETF allocation and today's stock list, in one read."""
        from . import execution
        return execution.overview(root)

    @app.get("/api/freshness")
    def freshness():
        """Whether each daily product is current, and when its fixed job runs next."""
        from . import execution
        return execution.freshness(root)

    @app.get("/api/execution/books")
    def execution_books():
        from . import execution
        return execution.books(root)

    @app.get("/api/execution/books/{name}")
    def execution_book(name: str):
        from . import execution
        return execution.book(root, name)

    @app.get("/api/execution/shadow")
    def execution_shadow():
        from . import execution
        return execution.shadow(root)

    @app.get("/api/execution/shadow/variants")
    def execution_shadow_variants():
        """The four frozen E1 weightings, one row per book, read straight from their ledgers."""
        from . import execution
        return execution.variant_books(root)

    @app.get("/api/execution/shadow/alloc")
    def execution_shadow_alloc():
        """The three allocation shadow books; a record, not a result, until the frozen read date."""
        from . import execution
        return execution.alloc_books(root)

    @app.get("/api/recommend/unified")
    def recommend_unified(book: str = "paper", cash_safe: bool = False):
        """Today's all-asset recommendation for one book, computed from its own NAV and peak.

        Read-only: the response is the decision, not the fill.  Booking it is a command-line
        action (``tools.daily_allocation --apply``) because this API cannot place orders.
        """
        from tools import daily_allocation
        return daily_allocation.recommendation(book=book, cash_safe=cash_safe)

    from .workbench import router as workbench_router
    app.include_router(workbench_router(root))

    dist = root / "web/dist"
    if dist.exists():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app
