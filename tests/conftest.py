"""pytest 共享 fixtures。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PARQUET = PROJECT_ROOT / "tests" / "fixtures" / "synthetic_contract_data.parquet"


@pytest.fixture(scope="session")
def synthetic_df() -> pd.DataFrame:
    """加载合成合约数据 fixture。"""
    if not FIXTURE_PARQUET.is_file():
        pytest.skip(f"fixture missing, run: python scripts/make_fixtures.py ({FIXTURE_PARQUET})")
    return pd.read_parquet(FIXTURE_PARQUET)
