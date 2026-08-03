"""时间切分（规格书 §4.2、§9）。

- 按日期边界切分，包含式边界，按实际交易日截取。
- 序列样本归属以预测时点 t 为准（§4.3 第 5 条）：验证/测试允许使用此前
  日期段的历史特征作为上下文，但标签归属必须在当前数据集内。
- 切分结果以原 DataFrame 索引记录，便于 SequenceDataset 追溯原始表位置。
"""

from __future__ import annotations

import pandas as pd

SPLIT_ORDER = ["train", "validation", "test"]


def split_by_dates(
    df: pd.DataFrame,
    *,
    train: tuple[str, str],
    validation: tuple[str, str],
    test: tuple[str, str],
    date_col: str = "date",
    allow_empty: bool = False,
) -> dict[str, pd.DataFrame]:
    """按包含式日期边界切分。

    Args:
        df: 已删除标签尾部、按日期升序的建模表。
        train/validation/test: (start, end) 字符串日期对（YYYY-MM-DD）。
        date_col: 日期列名。
        allow_empty: 允许某个切分为空（集成测试用小数据时置 True）。

    Returns:
        {split: DataFrame}，各切分保留 df 的原始索引。
    """
    dates = pd.to_datetime(df[date_col])
    bounds = {
        "train": (pd.Timestamp(train[0]), pd.Timestamp(train[1])),
        "validation": (pd.Timestamp(validation[0]), pd.Timestamp(validation[1])),
        "test": (pd.Timestamp(test[0]), pd.Timestamp(test[1])),
    }
    splits: dict[str, pd.DataFrame] = {}
    for split, (lo, hi) in bounds.items():
        mask = (dates >= lo) & (dates <= hi)
        sub = df.loc[mask.to_numpy()].copy()
        if sub.empty and not allow_empty:
            raise ValueError(
                f"split {split!r} [{lo.date()}..{hi.date()}] has no rows; "
                f"data range: {dates.min().date()} .. {dates.max().date()}"
            )
        splits[split] = sub
    return splits


def build_split_manifest(splits: dict[str, pd.DataFrame], **extra) -> dict:
    """生成 split_manifest.json 内容（§4.2、§8.3）。"""
    manifest: dict = {"splits": {}}
    for split in SPLIT_ORDER:
        sub = splits[split]
        manifest["splits"][split] = {
            "n_rows": int(len(sub)),
            "start_date": str(pd.to_datetime(sub["date"]).min().date()) if len(sub) else None,
            "end_date": str(pd.to_datetime(sub["date"]).max().date()) if len(sub) else None,
        }
    manifest["total_rows"] = int(sum(len(splits[s]) for s in SPLIT_ORDER))
    manifest.update(extra)
    return manifest
