"""Free-model picker: ranking is deterministic, probing is not."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.pick_free_model import rank


class TestRank(unittest.TestCase):
    def test_preferred_family_first_then_context(self):
        models = [
            {"id": "vendor/unknown-huge:free", "ctx": 1_000_000},
            {"id": "google/gemma-4-31b-it:free", "ctx": 262_144},
            {"id": "nvidia/nemotron-3-ultra-550b-a55b:free", "ctx": 1_000_000},
        ]
        self.assertEqual(
            [m["id"] for m in rank(models)],
            ["nvidia/nemotron-3-ultra-550b-a55b:free",
             "google/gemma-4-31b-it:free",
             "vendor/unknown-huge:free"],
        )

    def test_unknown_families_fall_back_to_context_then_id(self):
        models = [{"id": "b/x:free", "ctx": 100}, {"id": "a/x:free", "ctx": 100},
                  {"id": "c/x:free", "ctx": 500}]
        self.assertEqual([m["id"] for m in rank(models)], ["c/x:free", "a/x:free", "b/x:free"])


if __name__ == "__main__":
    unittest.main()
