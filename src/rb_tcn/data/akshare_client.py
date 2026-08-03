"""AKShare 数据下载客户端：封装 futures_zh_daily_sina、本地缓存、断点续拉（规格书 §6.1）。

设计：
- 每个合约一个 parquet 缓存文件：``data/raw/{product}/{symbol}.parquet``。
- 断点续拉：缓存完整（数据末日在 end_date 之后且接口末日在缓存末日后无新增）则跳过；
  否则删除过期缓存重新拉取。合约数据不可增量拼接（避免重复日期与格式漂移），
  以"重新拉取"实现断点续拉。
- 空数据容错：部分早期合约（如 I1901）接口返回空并抛
  ``ValueError: Length mismatch``（akshare 内部 bug），统一视为"该合约无数据"。
- 元数据：下载完成写入 ``data/raw/download_manifest.json``，
  记录接口名、akshare 版本、每合约行数与首末日期、拉取时间。
"""

from __future__ import annotations

import json
import logging
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any
import pandas as pd

from ..constants import DATA_RAW
from .schema import cache_path_for, normalize_contract_table, validate_raw_table

logger = logging.getLogger(__name__)

INTERFACE_NAME = "futures_zh_daily_sina"
MIN_PARTIAL_ROWS = 20  # 有数据但行数过少视为拉取异常


class EmptyContractDataError(Exception):
    """接口返回空数据（合约未上市或无数据）。"""


class ContractDownloadError(Exception):
    """单个合约拉取失败（网络或接口异常）。"""


def _fetch_sina(symbol: str) -> pd.DataFrame:
    """调用 akshare 接口并做基础清洗，返回原始字段表。

    空数据以 ``ValueError: Length mismatch`` 形式抛出（akshare 1.18.80 实测），
    统一映射为 :class:`EmptyContractDataError`。
    """
    try:
        import akshare as ak
    except ImportError as exc:  # pragma: no cover
        raise ContractDownloadError(f"akshare not installed: {exc}") from exc

    try:
        raw = ak.futures_zh_daily_sina(symbol=symbol)
    except ValueError as exc:
        msg = str(exc)
        if "Length mismatch" in msg or "Expected axis has 0 elements" in msg:
            raise EmptyContractDataError(
                f"{symbol}: sina returned empty data ({msg[:80]})") from exc
        raise ContractDownloadError(f"{symbol}: akshare ValueError: {msg[:200]}") from exc
    except Exception as exc:  # 网络/接口异常：单个合约失败不影响整体
        raise ContractDownloadError(f"{symbol}: {type(exc).__name__}: {str(exc)[:200]}") from exc

    if raw is None or raw.empty:
        raise EmptyContractDataError(f"{symbol}: empty dataframe returned")
    if "date" not in raw.columns:
        raise ContractDownloadError(f"{symbol}: response missing 'date' column")
    return raw


def download_contract(
    symbol: str,
    product: str,
    contract_year: int,
    contract_month: int,
    *,
    end_date: date | str,
    raw_dir: Path | None = None,
    source: str = INTERFACE_NAME,
    overwrite: bool = False,
    retries: int = 3,
) -> tuple[Path, bool]:
    """下载并缓存单个合约；返回 (缓存路径, 是否新拉取)。

    断点续拉规则：缓存存在且完整（§20.2 校验通过 + 数据覆盖到交割日附近）则复用；
    否则重拉。重拉失败抛出 :class:`ContractDownloadError` 交由调用方决定。
    """
    raw_dir = Path(raw_dir) if raw_dir is not None else DATA_RAW
    end = pd.Timestamp(end_date)
    cache = cache_path_for(symbol, product, raw_dir)
    # 合约交割日近似（当月 10 日，与 contract_codes.delivery_date 一致）：
    # 数据只能覆盖到交割日前后，已交割合约不要求覆盖 end_date
    delivery = pd.Timestamp(date(contract_year, contract_month, 10))
    coverage_target = min(end, delivery - pd.Timedelta(days=1))

    if not overwrite and cache.is_file():
        try:
            cached = pd.read_parquet(cache)
            validate_raw_table(cached, symbol=symbol, product=product,
                               source=source)
            if pd.Timestamp(cached["date"].max()).normalize() >= coverage_target:
                logger.debug("cache hit: %s (%d rows)", symbol, len(cached))
                return cache, False
            logger.info("cache stale (ends %s < %s): re-fetching %s",
                        cached["date"].max(), coverage_target.date(), symbol)
        except (ValueError, KeyError) as exc:
            logger.warning("cache invalid for %s (%s): re-fetching", symbol, exc)

    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            raw = _fetch_sina(symbol)
            if len(raw) < MIN_PARTIAL_ROWS:
                raise ContractDownloadError(
                    f"{symbol}: only {len(raw)} rows, likely partial data")
            table = normalize_contract_table(
                raw, symbol=symbol, product=product, source=source,
                contract_year=contract_year, contract_month=contract_month)
            n_fixed = table.attrs.get("settle_ffill_corrected", 0)
            if n_fixed:
                logger.warning(
                    "%s: corrected %d settle=0 rows by forward fill (sina quirk)",
                    symbol, n_fixed)
            if pd.Timestamp(table["date"].max()).normalize() < end.normalize():
                # 合约已到期：真实末日在 end 之前是正常的（不当作 stale）
                logger.debug("symbol %s ends %s (delisted before %s)",
                             symbol, table["date"].max().date(), end.date())
            cache.parent.mkdir(parents=True, exist_ok=True)
            table.to_parquet(cache, index=False)
            logger.info("downloaded %s: %d rows, %s ~ %s",
                        symbol, len(table), table["date"].min().date(),
                        table["date"].max().date())
            return cache, True
        except EmptyContractDataError:
            raise
        except Exception as exc:
            last_error = exc
            logger.warning("fetch %s attempt %d/%d failed: %s",
                           symbol, attempt + 1, retries, exc)
            if attempt + 1 < retries:
                time.sleep(1.0 + attempt)
    raise ContractDownloadError(
        f"{symbol}: all {retries} attempts failed: {last_error}") from last_error


def download_contracts(
    symbols: list[dict[str, Any]],
    *,
    end_date: date | str,
    raw_dir: Path | None = None,
    overwrite: bool = False,
    retries: int = 3,
) -> tuple[list[Path], dict[str, str], Path]:
    """批量下载：返回 (成功缓存列表, symbol->状态, 清单路径)。

    状态取值：``downloaded``（新拉）、``cached``（复用缓存）、``empty``（无数据）。
    网络/接口异常抛 ContractDownloadError（含失败列表），由脚本记录并中止。
    """
    raw_dir = Path(raw_dir) if raw_dir is not None else DATA_RAW
    manifest_path = raw_dir / "download_manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}

    statuses: dict[str, str] = {}
    failures: list[str] = []
    for entry in symbols:
        symbol = entry["symbol"]
        try:
            _, fresh = download_contract(
                symbol,
                entry["product"],
                entry["contract_year"],
                entry["contract_month"],
                end_date=end_date,
                raw_dir=raw_dir,
                overwrite=overwrite,
                retries=retries,
            )
            statuses[symbol] = "downloaded" if fresh else "cached"
        except EmptyContractDataError as exc:
            statuses[symbol] = "empty"
            logger.info("no data for %s: %s", symbol, exc)
        except ContractDownloadError as exc:
            failures.append(symbol)
            logger.error("download failed for %s: %s", symbol, exc)

    if failures:
        raise ContractDownloadError(f"failed contracts: {failures}")

    try:
        import akshare as ak
        ak_version = ak.__version__
    except Exception:
        ak_version = None

    manifest[datetime.now().isoformat(timespec="seconds")] = {
        "interface": INTERFACE_NAME,
        "akshare_version": ak_version,
        "statuses": statuses,
        "n_ok": int(sum(1 for s in statuses.values() if s in ("downloaded", "cached"))),
        "n_empty": int(sum(1 for s in statuses.values() if s == "empty")),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                             encoding="utf-8")

    ok_paths = [
        cache_path_for(entry["symbol"], entry["product"], raw_dir)
        for entry in symbols
        if statuses.get(entry["symbol"]) in ("downloaded", "cached")
        and cache_path_for(entry["symbol"], entry["product"], raw_dir).is_file()
    ]
    return ok_paths, statuses, manifest_path
