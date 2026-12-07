from insight_agent.eval.compare import Rows, results_equal


def test_unordered_comparison_keeps_multiplicities_and_nulls():
    expected = Rows(column_types=["BIGINT"], rows=[[2], [None], [2]])
    permuted = Rows(column_types=["INTEGER"], rows=[[2], [2], [None]])
    changed = Rows(column_types=["BIGINT"], rows=[[2], [None], [None]])

    assert results_equal(expected, permuted, ordered=False)
    assert not results_equal(expected, permuted, ordered=True)
    assert not results_equal(expected, changed, ordered=False)


def test_numeric_types_and_floating_tolerance():
    money = Rows(column_types=["DECIMAL(10,2)"], rows=[["105.10"]])
    same_money = Rows(column_types=["DECIMAL(20,4)"], rows=[["105.1000"]])
    floats = Rows(column_types=["DOUBLE"], rows=[[0.0], [0.00000015]])
    near = Rows(column_types=["FLOAT"], rows=[[0.00000008], [-0.00000005]])

    assert results_equal(money, same_money, ordered=True)
    assert not results_equal(money, Rows(column_types=["DOUBLE"], rows=[[105.1]]), ordered=True)
    assert results_equal(floats, near, ordered=False)
    assert not results_equal(floats, near, ordered=True)


def test_dates_and_temporal_offsets():
    expected = Rows(column_types=["DATE", "TIMESTAMP WITH TIME ZONE"],
                    rows=[["2026-10-01", "2026-10-01T00:00:00+08:00"]])
    same_instant = Rows(column_types=["DATE", "TIMESTAMPTZ"], rows=[["2026-10-01", "2026-09-30T16:00:00Z"]])
    same_wall_time = Rows(column_types=["DATE", "TIMESTAMPTZ"],
                         rows=[["2026-10-01", "2026-10-01T00:00:00+00:00"]])

    assert results_equal(expected, same_instant, ordered=True)
    assert not results_equal(expected, same_wall_time, ordered=True)
