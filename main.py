"""CLI entrypoint for Smart Room Edge Gateway."""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time

from edge.config import get_edge_settings
from edge.gateway import SmartRoomGateway
from edge.web_ui import create_edge_ui_app

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Smart Room Raspberry Pi Edge Gateway")
    parser.add_argument("--no-ui", action="store_true", help="Run headless without local FastAPI UI")
    args = parser.parse_args()

    settings = get_edge_settings()
    gateway = SmartRoomGateway(settings)
    gateway.start()

    def _shutdown(signum, frame):  # type: ignore[no-untyped-def]
        gateway.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    if settings.web_ui_enabled and not args.no_ui:
        import uvicorn

        app = create_edge_ui_app(gateway)
        try:
            uvicorn.run(app, host=settings.web_ui_host, port=settings.web_ui_port, log_level="info")
        finally:
            gateway.stop()
    else:
        try:
            while True:
                time.sleep(1.0)
        finally:
            gateway.stop()


if __name__ == "__main__":
    main()
