from dataclasses import dataclass
from pathlib import Path

@dataclass
class Paths():
    root: Path = Path(__file__).parent
    data: Path = root / "data"
    data_raw: Path  = data / "raw"
    data_processed: Path = data / "processed"
    models: Path = root / "models"


paths = Paths()