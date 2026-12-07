import sys
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel

from insight_agent.database.schema import DATASET, TABLES, Dataset, Table


class MetricDefinition(BaseModel, frozen=True):
    name: str
    title: str
    definition: str
    time_basis: str
    unit: str
    gold_queries: tuple[str, ...]
    zero_denominator: str | None = None


@dataclass(frozen=True)
class Catalog:
    dataset: Dataset
    recent_six_months_start: date
    date_convention: str
    tables: tuple[Table, ...]
    metrics: tuple[MetricDefinition, ...]


@lru_cache(maxsize=1)
def metric_definitions() -> tuple[MetricDefinition, ...]:
    config_path = Path(__file__).resolve().parents[3] / "config" / "metric_definitions.yaml"
    if not config_path.is_file():
        config_path = Path(sys.prefix) / "share" / "insight-agent" / "metric_definitions.yaml"
    with config_path.open(encoding="utf-8") as config:
        content = yaml.safe_load(config)
    return tuple(MetricDefinition.model_validate(metric) for metric in content["metrics"])


def get_catalog(table_name: str | None = None) -> Catalog:
    tables = tuple(TABLES.values()) if table_name is None else (TABLES[table_name],)
    anchor = DATASET.as_of_date
    year, month = divmod(anchor.year * 12 + anchor.month - 6, 12)
    return Catalog(
        dataset=DATASET,
        recent_six_months_start=date(year, month + 1, 1),
        date_convention="日期为上海本地自然日。最近六个月含截至日所在月，从第六个月的月初至截至日，首尾均包含。",
        tables=tables,
        metrics=metric_definitions(),
    )
