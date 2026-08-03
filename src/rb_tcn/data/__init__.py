"""data 子包：数据获取、连续合约构建与质量报告（规格书 §6）。"""

from .akshare_client import (
    EmptyContractDataError,
    ContractDownloadError,
    download_contract,
    download_contracts,
)
from .calendar import align_auxiliary, build_main_calendar
from .contract_codes import (
    Contract,
    enumerate_contracts,
    month_gap,
    next_standard_contract,
    standard_months,
)
from .continuous_contract import (
    CONTINUOUS_COLUMNS,
    attach_auxiliary_matches,
    build_continuous_contract,
)
from .pipeline import build_continuous_pipeline
from .quality_report import report_continuous, report_raw_table, write_quality_report
from .schema import RAW_COLUMNS, SINA_COLUMN_MAP, normalize_contract_table, validate_raw_table

__all__ = [
    "EmptyContractDataError",
    "ContractDownloadError",
    "download_contract",
    "download_contracts",
    "align_auxiliary",
    "build_main_calendar",
    "Contract",
    "enumerate_contracts",
    "month_gap",
    "next_standard_contract",
    "standard_months",
    "CONTINUOUS_COLUMNS",
    "attach_auxiliary_matches",
    "build_continuous_contract",
    "build_continuous_pipeline",
    "report_continuous",
    "report_raw_table",
    "write_quality_report",
    "RAW_COLUMNS",
    "SINA_COLUMN_MAP",
    "normalize_contract_table",
    "validate_raw_table",
]
