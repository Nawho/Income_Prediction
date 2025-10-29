import logging
from logging.handlers import RotatingFileHandler
import sys
from config import paths

MAX_LOG_SIZE = 100 * 1024 * 1024  # 100 MB
BACKUP_COUNT = 3


class Logger:
    def __init__(self, name: str | None = None):
        log_dir = paths.logs
        if not log_dir.exists():
            log_dir.mkdir(parents=True, exist_ok=True)

        self._name = name
        logger_id = name if name else "default"

        self.logger = logging.getLogger(logger_id)
        self.logger.setLevel(logging.DEBUG)
        self.logger.propagate = False

        if not self.logger.handlers:
            formatter = logging.Formatter(
                "%(asctime)s - %(levelname)s - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )

            # Console handler (UTF-8)
            stream_handler = logging.StreamHandler(sys.stdout)
            stream_handler.setFormatter(formatter)
            if hasattr(stream_handler.stream, "reconfigure"):
                try:
                    stream_handler.stream.reconfigure(encoding="utf-8")
                except Exception:
                    pass
            self.logger.addHandler(stream_handler)

            # File handler (rotating)
            log_file = log_dir / "app.log"
            file_handler = RotatingFileHandler(
                log_file,
                maxBytes=MAX_LOG_SIZE,
                backupCount=BACKUP_COUNT,
                encoding="utf-8",
            )
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)

            file_size = log_file.stat().st_size if log_file.exists() else 0
            size_mb = round(file_size / (1024 * 1024), 2)
            self.logger.debug(f"Initial log file size: {size_mb} MB")

    def _format(self, message: str) -> str:
        return f"[{self._name}] - {message}" if self._name else message

    def debug(self, message):
        self.logger.debug(self._format(message))

    def info(self, message):
        self.logger.info(self._format(message))

    def warning(self, message):
        self.logger.warning(self._format(message))

    def error(self, message):
        self.logger.error(self._format(message))
        import traceback

        exc_info = traceback.format_exc()
        if exc_info and "NoneType: None" not in exc_info:
            self.logger.error(f"Stack trace:\n{exc_info}")

    def set_level(self, level):
        self.logger.setLevel(level)

    def clear_logs(self):
        """Clear the main log file."""
        log_dir = PROJECT_PATHS.logs
        log_file = log_dir / "app.log"
        if log_file.exists():
            log_file.write_text("", encoding="utf-8")
            self.logger.info("Log file cleared.")
        else:
            self.logger.warning("Log file does not exist, nothing to clear.")
