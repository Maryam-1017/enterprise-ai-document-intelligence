"""Hugging Face Space entry point (Gradio SDK, CPU Basic).

Docker Spaces became a paid feature, so this Space runs under the Gradio SDK
instead. That SDK does not give us a Dockerfile, which costs us two things
and forces the arrangement below:

  1. There is no Node in the image, so the React frontend cannot be built
     here. It is built locally and the output committed under
     frontend/dist, which FastAPI then serves as static files.

  2. There is no build step to seed the demo workspace into the image, so
     seeding happens at runtime — on a background thread, after the port is
     already bound. Seeding takes a couple of minutes on two cores, and a
     Space that has not answered on :7860 by then looks dead to the platform.
     Binding first and seeding behind it keeps startup instant.

The thread is safe here in a way it would not be across processes: it shares
this process's SQLAlchemy engine, so SQLite sees one writer rather than two
fighting over the same file.

Run it the same way locally:
    python app.py
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "backend"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(name)s: %(message)s")
logger = logging.getLogger("space")

# Written before anything imports app.config, which reads these at import time.
os.environ.setdefault("ENVIRONMENT", "production")
os.environ.setdefault("STORAGE_DIR", str(ROOT / "data" / "documents"))
os.environ.setdefault("DATABASE_URL", f"sqlite:///{ROOT / 'data' / 'app.db'}")
os.environ.setdefault("FRONTEND_DIR", str(ROOT / "frontend" / "dist"))

PORT = int(os.environ.get("PORT") or os.environ.get("GRADIO_SERVER_PORT") or 7860)


def require_secret_key() -> bool:
    """app/config.py refuses to boot in production without one, and rightly so.

    A per-process key would silently sign every visitor out on each restart.
    Checked here so the log says what to do instead of printing a traceback.
    """
    if os.environ.get("SECRET_KEY"):
        return True

    import secrets

    logger.error(
        "\n"
        "================================================================\n"
        " SECRET_KEY is not set.\n"
        "\n"
        " It signs session tokens. Without it, a restart would sign out\n"
        " everyone, so the app refuses to start in production.\n"
        "\n"
        " Space settings -> Variables and secrets -> New secret\n"
        "     Name:  SECRET_KEY\n"
        "     Value: %s\n"
        "================================================================",
        secrets.token_urlsafe(48),
    )
    return False


def seed_demo_workspace() -> None:
    """Populate the demo workspace, if this instance has an empty disk.

    A Space restarts onto a clean filesystem, so this runs on most boots. It
    is idempotent: an existing demo user is reused and the content-addressed
    store rejects a second copy of the same bytes.
    """
    try:
        from scripts.seed_demo import main as seed

        logger.info("Seeding the demo workspace in the background…")
        seed()
        logger.info("Demo workspace ready.")
    except Exception:
        logger.exception("Seeding failed. The app stays up with an empty workspace.")


def main() -> int:
    if not require_secret_key():
        return 1

    import uvicorn

    from app.database.session import init_db
    from app.main import app as fastapi_app

    frontend = Path(os.environ["FRONTEND_DIR"])
    if (frontend / "index.html").is_file():
        logger.info("Serving the built frontend from %s", frontend)
    else:
        logger.warning(
            "No built frontend at %s. The API will answer but there is no UI. "
            "Run `npm run build` in frontend/ and commit frontend/dist. "
            "Present there: %s",
            frontend,
            sorted(p.name for p in frontend.iterdir()) if frontend.is_dir() else "(no such directory)",
        )

    # Create the schema once, here, before anything concurrent starts.
    # init_db() is safe to call from several threads now, but doing it up
    # front means the lifespan and the seeding thread both find the tables
    # already there and do nothing, rather than relying on the guard.
    init_db()

    threading.Thread(target=seed_demo_workspace, name="seed", daemon=True).start()

    logger.info("Serving on 0.0.0.0:%d", PORT)
    uvicorn.run(fastapi_app, host="0.0.0.0", port=PORT, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
