"""Workflow files are validated in CI: a duplicate key once broke the daily job."""

import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).parent.parent


class _Strict(yaml.SafeLoader):
    pass


def _no_duplicate_keys(loader, node, deep=False):
    seen = set()
    for key, _ in node.value:
        if key.value in seen:
            raise ValueError(f"duplicate key '{key.value}' at line {key.start_mark.line + 1}")
        seen.add(key.value)
    return loader.construct_mapping(node, deep)


_Strict.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _no_duplicate_keys)


class TestWorkflows(unittest.TestCase):
    def _load(self, path):
        return yaml.load(path.read_text(encoding="utf-8"), Loader=_Strict)

    def test_workflows_parse_without_duplicate_keys(self):
        files = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
        self.assertTrue(files)
        for path in files:
            with self.subTest(workflow=path.name):
                doc = self._load(path)
                self.assertTrue(doc.get("jobs"), "workflow must define jobs")
                for name, job in doc["jobs"].items():
                    self.assertIn("runs-on", job, f"{path.name}:{name}")
                    for step in job.get("steps") or []:
                        self.assertTrue("run" in step or "uses" in step,
                                        f"{path.name}:{name} step {step.get('name')}")
                        if "env" in step:
                            self.assertIsInstance(step["env"], dict)

    def test_commentary_step_keeps_every_llm_key(self):
        doc = self._load(ROOT / ".github" / "workflows" / "daily-signals.yml")
        steps = {s.get("name"): s for s in doc["jobs"]["scan"]["steps"]}
        env = steps["AI market commentary (optional)"]["env"]
        for key in ("OPENROUTER_API_KEY", "OPENROUTER_API_KEY_2",
                    "DEEPSEEK_API_KEY", "MINIMAX_API_KEY"):
            self.assertIn(key, env)

    def test_env_step_survives_failed_scan(self):
        doc = self._load(ROOT / ".github" / "workflows" / "daily-signals.yml")
        steps = {s.get("name"): s for s in doc["jobs"]["scan"]["steps"]}
        step = steps["Downstream reads validated Supabase bars only"]
        self.assertTrue(step.get("continue-on-error"))
        self.assertIn('Path("signals.json").exists()', step["run"])
        self.assertIn("if not rows:", step["run"])


if __name__ == "__main__":
    unittest.main()
