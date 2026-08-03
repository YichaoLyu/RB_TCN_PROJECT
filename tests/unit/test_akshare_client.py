"""Phase 2：AKShare 客户端（字段映射、空数据容错、缓存与断点续拉）。"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from rb_tcn.data.akshare_client import (
    EmptyContractDataError,
    ContractDownloadError,
    download_contract,
    download_contracts,
)
from rb_tcn.data.schema import normalize_contract_table, validate_raw_table

def _sina_raw(n: int = 380) -> pd.DataFrame:
    """构造 n 行新浪格式原始数据（默认 380 个交易日 ≈ 1.5 年，覆盖交割日）。"""
    dates = pd.date_range("2018-05-16", periods=n, freq="B")
    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "open": 3420.0,
        "high": 3465.0,
        "low": 3420.0,
        "close": 3445.0,
        "volume": 9300,
        "hold": 5806,
        "settle": 3438.0,
    })


SINA_RAW = _sina_raw()


def _patch_sina(monkeypatch: pytest.MonkeyPatch, impl) -> None:
    """让 _fetch_sina 走真实 akshare 调用路径（空数据映射、异常包装）。"""
    monkeypatch.setattr("akshare.futures_zh_daily_sina", impl)


class TestNormalize:
    def test_column_map_and_dtypes(self) -> None:
        out = normalize_contract_table(SINA_RAW, symbol="RB1905", product="RB",
                                       source="sina", contract_year=2019,
                                       contract_month=5)
        assert list(out.columns) == [
            "date", "symbol", "product", "contract_year", "contract_month",
            "open", "high", "low", "close", "settle", "volume", "open_interest",
            "source",
        ]
        assert out["symbol"].iloc[0] == "RB1905"
        assert out["open_interest"].iloc[0] == 5806
        assert out["settle"].iloc[1] == 3438.0
        assert out["date"].iloc[1] == pd.Timestamp("2018-05-17")
        assert pd.api.types.is_datetime64_any_dtype(out["date"])

    def test_missing_required_column(self) -> None:
        with pytest.raises(KeyError):
            normalize_contract_table(SINA_RAW.drop(columns=["settle"]),
                                     symbol="RB1905", product="RB", source="sina",
                                     contract_year=2019, contract_month=5)

    def test_settle_zero_forward_filled(self) -> None:
        """新浪已知缺陷：settle=0 行按前一日结算价前向填充（实测 2019-04-30 等）。"""
        raw = _sina_raw(n=25)
        raw.loc[raw.index[5], "settle"] = 0.0
        out = normalize_contract_table(raw, symbol="RB1905", product="RB",
                                       source="sina", contract_year=2019,
                                       contract_month=5)
        assert out["settle"].iloc[5] == pytest.approx(3438.0)
        assert (out["settle"] > 0).all()
        assert out.attrs.get("settle_ffill_corrected") == 1

    def test_settle_zero_unfixable_dropped(self) -> None:
        """挂牌初期连续 settle=0 且无前值 → 丢弃这些行（实测 I2105 2020-07）。"""
        raw = _sina_raw(n=25)
        raw.loc[raw.index[:4], "settle"] = 0.0
        out = normalize_contract_table(raw, symbol="I2105", product="I",
                                       source="sina", contract_year=2021,
                                       contract_month=5)
        assert len(out) == len(raw) - 4
        assert (out["settle"] > 0).all()
        assert out["date"].min() == pd.Timestamp(raw["date"].iloc[4])
        assert out.attrs.get("settle_rows_dropped") == 4


class TestValidate:
    def test_accepts_valid(self) -> None:
        df = normalize_contract_table(SINA_RAW, symbol="RB1905", product="RB",
                                      source="sina", contract_year=2019,
                                      contract_month=5)
        validate_raw_table(df, symbol="RB1905", product="RB", source="sina")

    def test_non_positive_settle(self) -> None:
        bad = normalize_contract_table(SINA_RAW, symbol="RB1905", product="RB",
                                       source="sina", contract_year=2019,
                                       contract_month=5)
        bad.loc[0, "settle"] = 0.0
        with pytest.raises(ValueError, match="settle"):
            validate_raw_table(bad, symbol="RB1905", product="RB", source="sina")

    def test_duplicate_dates(self) -> None:
        bad = normalize_contract_table(SINA_RAW, symbol="RB1905", product="RB",
                                       source="sina", contract_year=2019,
                                       contract_month=5)
        with pytest.raises(ValueError, match="duplicated"):
            validate_raw_table(pd.concat([bad, bad.iloc[[0]]], ignore_index=True),
                               symbol="RB1905", product="RB", source="sina")

    def test_high_below_low(self) -> None:
        bad = normalize_contract_table(SINA_RAW, symbol="RB1905", product="RB",
                                       source="sina", contract_year=2019,
                                       contract_month=5)
        bad.loc[0, ["high", "low"]] = [100.0, 200.0]
        with pytest.raises(ValueError, match="high"):
            validate_raw_table(bad, symbol="RB1905", product="RB", source="sina")


class TestDownload:
    def test_cache_hit_and_refetch(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ) -> None:
        calls: list[str] = []

        def fake_fetch(symbol: str) -> pd.DataFrame:
            calls.append(symbol)
            return SINA_RAW.copy()

        _patch_sina(monkeypatch, fake_fetch)
        monkeypatch.setattr("rb_tcn.data.akshare_client.DATA_RAW", tmp_path)

        p1, fresh1 = download_contract(
            "RB1905", "RB", 2019, 5, end_date="2018-06-30")
        p2, fresh2 = download_contract(
            "RB1905", "RB", 2019, 5, end_date="2018-06-30")
        assert fresh1 and not fresh2
        assert calls == ["RB1905"]  # 第二次命中缓存，未再拉取
        assert p1 == p2 == tmp_path / "rb" / "RB1905.parquet"
        assert p1.is_file()

    def test_delisted_contract_cache_never_stale(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ) -> None:
        """已交割合约：数据末日在交割日附近即视为新鲜，不得反复重拉。"""
        calls: list[str] = []

        def fake_fetch(symbol: str) -> pd.DataFrame:
            calls.append(symbol)
            return SINA_RAW.copy()

        _patch_sina(monkeypatch, fake_fetch)
        monkeypatch.setattr("rb_tcn.data.akshare_client.DATA_RAW", tmp_path)

        download_contract("RB1905", "RB", 2019, 5, end_date="2026-06-30")
        download_contract("RB1905", "RB", 2019, 5, end_date="2026-06-30")
        assert calls == ["RB1905"]  # 交割日前的覆盖目标已满足，不重拉

    def test_stale_cache_refetched(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ) -> None:
        """预置一个数据不足的缓存 → 视为 stale 重拉。"""
        calls: list[str] = []

        def fake_fetch(symbol: str) -> pd.DataFrame:
            calls.append(symbol)
            return _sina_raw()

        _patch_sina(monkeypatch, fake_fetch)
        monkeypatch.setattr("rb_tcn.data.akshare_client.DATA_RAW", tmp_path)

        # 预置短缓存（只到 2018-07 附近，远早于交割日 2019-05-09）
        short = _sina_raw(n=30)
        cache_dir = tmp_path / "rb"
        cache_dir.mkdir(parents=True, exist_ok=True)
        normalize_contract_table(short, symbol="RB1905", product="RB",
                                 source="sina", contract_year=2019,
                                 contract_month=5).to_parquet(
            cache_dir / "RB1905.parquet", index=False)

        download_contract("RB1905", "RB", 2019, 5, end_date="2020-12-31")
        assert calls == ["RB1905"]  # 缓存过期 → 重新拉取

    def test_empty_contract_raises(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ) -> None:
        def empty(symbol: str) -> pd.DataFrame:
            raise ValueError("Length mismatch: Expected axis has 0 elements")

        _patch_sina(monkeypatch, empty)
        monkeypatch.setattr("rb_tcn.data.akshare_client.DATA_RAW", tmp_path)
        with pytest.raises(EmptyContractDataError):
            download_contract("I1901", "I", 2019, 1, end_date="2019-06-30")

    def test_fetch_retries_then_fails(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ) -> None:
        def flaky(symbol: str) -> pd.DataFrame:
            raise ConnectionError("boom")

        _patch_sina(monkeypatch, flaky)
        monkeypatch.setattr("rb_tcn.data.akshare_client.DATA_RAW", tmp_path)
        monkeypatch.setattr("rb_tcn.data.akshare_client.time.sleep", lambda _: None)
        with pytest.raises(ContractDownloadError, match="all 2 attempts failed"):
            download_contract("RB1905", "RB", 2019, 5, end_date="2019-06-30",
                              retries=2)

    def test_too_few_rows_raises(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ) -> None:
        _patch_sina(monkeypatch, lambda symbol: _sina_raw(n=5))
        monkeypatch.setattr("rb_tcn.data.akshare_client.DATA_RAW", tmp_path)
        monkeypatch.setattr("rb_tcn.data.akshare_client.MIN_PARTIAL_ROWS", 10)
        with pytest.raises(ContractDownloadError, match="partial"):
            download_contract("RB1905", "RB", 2019, 5, end_date="2019-06-30")


class TestDownloadContracts:
    def test_batch_with_mixed_status(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ) -> None:
        def fake_fetch(symbol: str) -> pd.DataFrame:
            if symbol == "I1901":  # 无数据合约
                raise ValueError("Length mismatch: Expected axis has 0 elements")
            return SINA_RAW.copy()

        _patch_sina(monkeypatch, fake_fetch)
        monkeypatch.setattr("rb_tcn.data.akshare_client.DATA_RAW", tmp_path)

        symbols = [
            {"symbol": "RB1905", "product": "RB", "contract_year": 2019,
             "contract_month": 5},
            {"symbol": "I1901", "product": "I", "contract_year": 2019,
             "contract_month": 1},
        ]
        paths, statuses, manifest_path = download_contracts(
            symbols, end_date="2019-06-30")
        assert statuses == {"RB1905": "downloaded", "I1901": "empty"}
        assert len(paths) == 1
        assert manifest_path.is_file()
        import json

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entry = list(manifest.values())[-1]
        assert entry["interface"] == "futures_zh_daily_sina"
        assert entry["statuses"]["RB1905"] == "downloaded"
        assert entry["statuses"]["I1901"] == "empty"

    def test_batch_failure_raises(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ) -> None:
        def flaky(symbol: str) -> pd.DataFrame:
            raise ConnectionError("network down")

        _patch_sina(monkeypatch, flaky)
        monkeypatch.setattr("rb_tcn.data.akshare_client.DATA_RAW", tmp_path)
        monkeypatch.setattr("rb_tcn.data.akshare_client.time.sleep", lambda _: None)
        with pytest.raises(ContractDownloadError, match="RB1905"):
            download_contracts(
                [{"symbol": "RB1905", "product": "RB", "contract_year": 2019,
                  "contract_month": 5}],
                end_date="2019-06-30", retries=1)
