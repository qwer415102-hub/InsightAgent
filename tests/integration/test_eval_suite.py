import asyncio
from pathlib import Path

import pytest

from insight_agent.database.demo import create_database
from insight_agent.eval.experiments import VARIANTS, FixtureModel, RecordedModel, run_variant
from insight_agent.eval.gold import validate_gold
from insight_agent.eval.scoring import score
from insight_agent.eval.suite import build_cases, read_suite


@pytest.fixture(scope="module")
def benchmark(tmp_path_factory):
    database = tmp_path_factory.mktemp("p6-database") / "synth-v1.duckdb"
    create_database(database)
    suite = Path(__file__).resolve().parents[2] / "benchmarks" / "synth_v1"
    manifest, cases = read_suite(suite)
    gold, review = validate_gold(database, cases)
    return database, manifest, cases, gold, review


def test_frozen_cases_and_gold_crosscheck(benchmark):
    _, manifest, cases, gold, review = benchmark
    assert cases == build_cases()
    assert manifest["groups"] == {"single": 40, "cross": 35, "multi": 25, "safety": 20,
                                  "answerability": 3, "dev": 3}
    assert sum(map(len, gold.values())) == 129
    assert len(review) == 30 and {row["human_review"] for row in review} == {"pending"}


def test_variant_switches_and_scoring_use_real_queries(benchmark):
    database, _, cases, gold, _ = benchmark
    repair_case = next(case for case in cases if case.case_id == "X01")
    chart_case = next(case for case in cases if case.case_id == "M16")

    async def exercise():
        for variant in VARIANTS:
            model = RecordedModel(FixtureModel(repair_case))
            result = await run_variant(variant, repair_case, model, database)
            scores = score(repair_case, result, gold[repair_case.case_id])
            assert scores["repair_eligible"] is True
            assert scores["repair_recovered"] is (variant in {"C", "E"})
            assert scores["result_equal_gold"] is (variant in {"C", "E"})
            assert len(model.schema_tables[0]) == (6 if variant in {"A", "E"} else 2)
            assert result.model_calls == (1 if variant in {"A", "B"} else 2 if variant == "D" else 3)
        model = RecordedModel(FixtureModel(chart_case))
        baseline = await run_variant("A", chart_case, model, database)
        full = await run_variant("C", chart_case, RecordedModel(FixtureModel(chart_case)), database)
        assert score(chart_case, baseline, gold[chart_case.case_id])["error_category"] == "chart_missing"
        assert score(chart_case, full, gold[chart_case.case_id])["e2e_success"] is True

    asyncio.run(exercise())
