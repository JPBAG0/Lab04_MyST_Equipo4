"""Configuracion de pytest: agrega code/ a la ruta y define datos sinteticos reproducibles."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

SEED = 42


@pytest.fixture
def precios_sinteticos() -> pd.DataFrame:
    """Caminata aleatoria horaria de 1,500 barras con OHLC coherente y volumen positivo."""
    rng = np.random.default_rng(SEED)
    n = 1_500
    cierre = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, n)))
    apertura = np.concatenate([[100.0], cierre[:-1]])
    amplitud = np.abs(rng.normal(0.0, 0.005, n))
    return pd.DataFrame(
        {
            "open": apertura,
            "high": np.maximum(apertura, cierre) * (1.0 + amplitud),
            "low": np.minimum(apertura, cierre) * (1.0 - amplitud),
            "close": cierre,
            "volumen_usdt": rng.uniform(1e5, 1e6, n),
            "operaciones": rng.integers(100, 1_000, n).astype(float),
        },
        index=pd.date_range("2020-01-01", periods=n, freq="h", name="fecha"),
    )
