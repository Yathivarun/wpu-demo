import numpy as np
from typing import Dict, List
from dataclasses import dataclass

@dataclass
class Identity:
    id: str
    facial_presentation: str
    embeddings: Dict[str, List[float]]