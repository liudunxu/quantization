"""Free-model picker: ranking is deterministic, probing is not."""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.pick_free_model import (
    candidate_models,
    configured_keys,
    free_models,
    rank,
    remaining_free_requests,
)


class TestRank(unittest.TestCase):
    def test_preferred_family_first_then_context(self):
        models = [
            {"id": "vendor/unknown-huge:free", "ctx": 1_000_000},
            {"id": "google/gemma-4-31b-it:free", "ctx": 262_144},
            {"id": "nvidia/nemotron-3-ultra-550b-a55b:free", "ctx": 1_000_000},
            {"id": "nvidia/nemotron-3.5-super-vl:free", "ctx": 1_000_000},
        ]
        self.assertEqual(
            [m["id"] for m in rank(models)],
            ["nvidia/nemotron-3.5-super-vl:free",
             "nvidia/nemotron-3-ultra-550b-a55b:free",
             "google/gemma-4-31b-it:free",
             "vendor/unknown-huge:free"],
        )

    def test_unknown_families_fall_back_to_context_then_id(self):
        models = [{"id": "b/x:free", "ctx": 100}, {"id": "a/x:free", "ctx": 100},
                  {"id": "c/x:free", "ctx": 500}]
        self.assertEqual([m["id"] for m in rank(models)], ["c/x:free", "a/x:free", "b/x:free"])

    def test_newer_version_wins_within_a_family(self):
        models = [{"id": "z-ai/glm-5.3:free", "ctx": 100, "created": 200},
                  {"id": "z-ai/glm-5.2:free", "ctx": 500, "created": 100}]
        self.assertEqual(rank(models)[0]["id"], "z-ai/glm-5.3:free")


class TestDiscovery(unittest.TestCase):
    def test_only_zero_cost_text_models_are_candidates(self):
        data = {"data": [
            {"id": "free/text:free", "context_length": 100, "created": 10,
             "pricing": {"prompt": "0", "completion": "0", "request": "0"},
             "architecture": {"output_modalities": ["text"]}},
            {"id": "request-fee", "context_length": 100,
             "pricing": {"prompt": "0", "completion": "0", "request": "0.1"},
             "architecture": {"output_modalities": ["text"]}},
            {"id": "audio:free", "context_length": 100,
             "pricing": {"prompt": "0", "completion": "0"},
             "architecture": {"output_modalities": ["text", "audio"]}},
        ]}
        with mock.patch("scripts.pick_free_model._get", return_value=data):
            self.assertEqual(free_models("key"),
                             [{"id": "free/text:free", "ctx": 100, "created": 10,
                               "reasoning": {}}])

    def test_candidates_skip_mandatory_reasoning_models(self):
        models = [{"id": "mandatory:free", "ctx": 100, "created": 20,
                   "reasoning": {"mandatory": True}},
                  {"id": "optional:free", "ctx": 100, "created": 10, "reasoning": {}}]
        with mock.patch("scripts.pick_free_model.free_models", return_value=models):
            self.assertEqual(candidate_models("key"), ["optional:free"])

    def test_reads_primary_and_backup_keys(self):
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "primary",
                                          "OPENROUTER_API_KEY_2": "backup"}):
            self.assertEqual(configured_keys(), ["primary", "backup"])

    def test_reads_remaining_daily_free_quota(self):
        payload = {"data": {"free_model_daily_requests": {"used": 49, "limit": 50,
                                                             "remaining": 1}}}
        with mock.patch("scripts.pick_free_model._get", return_value=payload) as get:
            self.assertEqual(remaining_free_requests("key"), 1)
        self.assertEqual(get.call_args.args[0], "/key")


if __name__ == "__main__":
    unittest.main()
