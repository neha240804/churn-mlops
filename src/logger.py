import logging
from pathlib import Path

# Create logs directory if it doesn't exist
log_dir = Path("logs")
log_dir.mkdir(exist_ok=True)

log_file = log_dir / "app.log"

logging.basicConfig(
    level=logging.INFO,
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler(),  # also print to stdout (e.g. Render logs)
    ],
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)