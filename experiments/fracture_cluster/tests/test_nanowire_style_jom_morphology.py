import unittest

from fracture_representation.nanowire_style_jom_morphology import (
    aggregate_metrics,
)


class AggregateMetricsTests(unittest.TestCase):
    def test_mixed_numeric_and_all_budgets_sort_without_type_error(self):
        per_seed_rows = [
            {
                "encoder": "encoder",
                "morphology": "morphology",
                "budget": "all",
                "f1": 0.8,
            },
            {
                "encoder": "encoder",
                "morphology": "morphology",
                "budget": 2,
                "f1": 0.6,
            },
            {
                "encoder": "encoder",
                "morphology": "morphology",
                "budget": 1,
                "f1": 0.4,
            },
        ]
        macro_rows = [
            {"encoder": "encoder", "budget": "all", "macro_f1": 0.8},
            {"encoder": "encoder", "budget": 2, "macro_f1": 0.6},
            {"encoder": "encoder", "budget": 1, "macro_f1": 0.4},
        ]

        rows = aggregate_metrics(per_seed_rows, macro_rows)

        self.assertEqual(
            [row["budget"] for row in rows],
            [1, 2, "all", 1, 2, "all"],
        )


if __name__ == "__main__":
    unittest.main()
