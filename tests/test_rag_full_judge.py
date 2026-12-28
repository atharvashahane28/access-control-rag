import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from test_rag_generation import fixture, mock_model
from src.config import load_config
from src.rag.build_full_judge import build
from src.rag.export_judge_test import permitted_gold
from src.rag.generation import encode, execute, sha


class FullJudgeTests(unittest.TestCase):
    def test_gold_permissions(self):
        self.assertEqual(permitted_gold([("a", 0), ("b", 1)], ["a", "b"], [True, False], 1), ["a"])
        with self.assertRaises(ValueError):
            permitted_gold([("a", 0)], ["a"], [False], 1)
        with self.assertRaises(ValueError):
            permitted_gold([("a", -1)], ["a"], [True], 1)

    def test_colab_and_resume(self):
        sample, bundle = fixture()
        records = []
        for pair in bundle["pairs"]:
            q = "Question " + str(pair["sample_id"])
            for ctx in pair["contexts"].values():
                ctx["prompt"] = ctx["prompt"].replace("Mock question", q)
            records.append(dict(pair={k: v for k, v in pair.items() if k != "contexts"},
                                question=q, gold=["gold"], gold_ids=["a"]))
        gold = encode(dict(records=records, split="test", sample_sha256=sha(sample)))
        nb = build(load_config(), sha(gold))
        cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root, gen = Path(temp) / "judge", Path(temp) / "gen"
            for parent in (root, gen):
                (parent / "inputs").mkdir(parents=True)
            (root / "inputs/gold.json").write_bytes(gold)
            (gen / "inputs/answer_sample.csv").write_bytes(sample)
            env = dict(root=root, generation=gen)
            exec(cells[0][cells[0].index("CALIBRATION_REVIEWED"):], env)
            for code in cells[1:7]:
                exec(code, env)
            with self.assertRaises(FileNotFoundError):
                exec(cells[7], env)
            (gen / "inputs/contexts.json").write_bytes(encode(bundle))
            (gen / "inputs/contexts.sha256").write_text(sha(encode(bundle)))
            with self.assertRaises(FileNotFoundError):
                exec(cells[7], env)
            self.assertFalse((gen / "runs").exists())
            execute(bundle, gen / "runs", env["generator_version"], factory=mock_model)
            for code in cells[7:]:
                exec(code, env)
            self.assertFalse((root / "runs").exists())
            self.assertEqual(env["phi"]["rubric"], "2.1")
            self.assertEqual(env["phi"]["max_new_tokens"], 384)
            batch = env["batch"]
            self.assertTrue(all(j["rule"] == env["RULE_21"] for j in batch["jobs"]
                                if j["metric"] == "correctness"))
            self.assertEqual(len(batch["cases"]), 4200)
            self.assertLess(len(batch["jobs"]), 4200 * 3)
            for job in batch["jobs"]:
                self.assertFalse({"source", "access_level", "user_id", "sample_id"} & job["data"].keys())
            def valid(cfg):
                def answer(prompt):
                    data = json.loads(prompt.split("\nDATA\n")[-1])
                    labels = list(data.get("evidence", {}))[:1]
                    return dict(raw=json.dumps(dict(score=1, reason="mock", evidence_ids=labels)),
                                truncated=False)
                return answer
            complete, table = env["grade"](batch, root / "mock", env["phi"], env["version"], factory=valid)
            self.assertEqual(len(table), 4200)
            self.assertEqual(sum("agreement" in row["adjusted"] for row in table), 3600)
            self.assertEqual(json.loads((complete / "scores_meta.json").read_bytes())["invalid_calls"], 0)
            self.assertEqual(table[0]["adjusted"]["correctness"], 1)
            # Exercise interruption and restart on a bounded subset of requests.
            batch["metadata"] = batch["metadata"][:7]
            batch["cases"] = batch["cases"][:7]
            batch["links"] = {c["name"]: batch["links"][c["name"]] for c in batch["cases"]}
            batch["jobs"] = batch["jobs"][:1 + max(i for m in batch["links"].values() for i in m.values())]
            def infer(prompt):
                return dict(raw="bad", truncated=False)
            args = batch, root / "runs", env["phi"], env["version"]
            answers = iter([infer("")])
            with self.assertRaises(StopIteration):
                env["grade"](*args, factory=lambda cfg: lambda prompt: next(answers))
            folder, scores = env["grade"](*args, factory=lambda cfg: infer)
            manifest = json.loads((folder / "scores_meta.json").read_bytes())
            self.assertEqual(manifest["retries"], sum(j["metric"] == "correctness" for j in batch["jobs"]))
            self.assertEqual(manifest["calls"], manifest["tasks"] + manifest["retries"])
            self.assertEqual(scores[0]["raw"]["correctness"], "ERROR")
            self.assertEqual(scores[0]["adjusted"]["correctness"], "ERROR")
            self.assertNotIn("agreement", scores[0]["raw"])
            self.assertEqual(scores[1]["adjusted"]["agreement"], 2)
            self.assertEqual(len(list(csv.DictReader(io.StringIO((folder / "scores.csv").read_text())))), 7)
            env["grade"](*args, review=True, factory=self.fail)
            (folder / "scores.csv").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                env["grade"](*args, review=True, factory=self.fail)
