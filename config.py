from dataclasses import dataclass
from pathlib import Path

@dataclass
class Paths():
    root: Path = Path(__file__).parent
    data: Path = root / "data"
    logs: Path = root / "logs"
    data_raw: Path  = data / "raw"
    data_processed: Path = data / "processed"
    models: Path = root / "models"
    eda: Path = root / "eda"


paths = Paths()