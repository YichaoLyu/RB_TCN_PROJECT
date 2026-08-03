"""生成合成数据 fixtures（确定性，种子 28）。

用法：
    python scripts/make_fixtures.py [--seed 28] [--out tests/fixtures/synthetic_contract_data.parquet]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 保证未安装（editable）时也能从仓库根运行
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rb_tcn.data.synthetic import save_fixture  # noqa: E402

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "synthetic_contract_data.parquet"


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic futures fixtures")
    parser.add_argument("--seed", type=int, default=28)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--overwrite", action="store_true", default=False)
    args = parser.parse_args()

    if args.out.exists() and not args.overwrite:
        print(f"[skip] fixture already exists: {args.out} (use --overwrite)")
        return 0

    path = save_fixture(args.out, seed=args.seed)
    meta_path = path.with_suffix(".meta.json")
    import json

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    print(f"[ok]   parquet: {path}")
    print(f"[ok]   meta:    {meta_path}")
    print(f"[info] seed={meta['seed']} rows={meta['n_rows']} symbols={meta['n_symbols']}")
    print(f"[info] symbols by product: {meta['symbols_by_product']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
