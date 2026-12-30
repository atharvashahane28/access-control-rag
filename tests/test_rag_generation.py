import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.config import load_config, REPO_ROOT
from src.rag.build_notebook import build
from src.rag.export_full import saved_rows
from src.rag.generation import check_points, encode, execute, sha


def fixture():
    cfg = load_config()
    sample = (REPO_ROOT / "results/answer_sample.csv").read_bytes()
    points = []
    for strategy in cfg["generation"]["strategies"]:
        for kind in cfg["generation"]["kinds"]:
            name = strategy + "_" + kind
            points.append(dict(name=name, strategy=strategy, kind=kind,
                               settings={"fixture": True}, topk_file=name))
    pairs = []
    for row in csv.DictReader(io.StringIO(sample.decode())):
        row["sample_id"] = int(row["sample_id"])
        row["workload_id"] = int(row["workload_id"])
        ids = list("abcde")
        contexts = {}
        for name, order in zip(["reference"] + [p["name"] for p in points],
                               [ids, ids, ids[::-1], [], ids[:1], ids, []], strict=True):
            prompt = json.dumps(dict(question="Mock question", passages=dict(enumerate(order, 1))))
            contexts[name] = dict(passage_ids=order, prompt=prompt)
        pairs.append(dict(row, contexts=contexts))
    return sample, dict(split="test", settings=cfg["rag"], seed=cfg["seed"],
                        points=points, sample_sha256=sha(sample), generation=cfg["generation"],
                        k=cfg["retrieval"]["k"], pairs=pairs)


def mock_model(_):
    return lambda prompt: dict(answer="Mock [1]" if json.loads(prompt)["passages"]
                               else "Insufficient evidence.", reached_limit=False, seconds=0)


class GenerationTests(unittest.TestCase):
    def test_notebook_end_to_end(self):
        sample, bundle = fixture()
        nb = json.loads((REPO_ROOT / "notebooks/10_answer_generation.ipynb").read_bytes())
        self.assertEqual(nb, build(load_config()))
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            inputs = root / "inputs"
            inputs.mkdir()
            (inputs / "answer_sample.csv").write_bytes(sample)
            env = {"root": root}
            for cell in nb["cells"]:
                if cell["cell_type"] != "code":
                    continue
                code = "".join(cell["source"])
                if "from google.colab" in code or "%pip" in code:
                    continue
                if code.startswith("spec ="):
                    csv_path = inputs / "answer_sample.csv"
                    csv_path.write_bytes((REPO_ROOT / "results/answer_sample_300.csv").read_bytes())
                    with self.assertRaisesRegex(ValueError, "CSV checksum"):
                        exec(code, env)
                    csv_path.write_bytes(sample)
                    with self.assertRaises(FileNotFoundError):
                        exec(code, env)
                    (inputs / "contexts.json").write_bytes(encode(bundle))
                    (inputs / "contexts.sha256").write_text(sha(encode(bundle)))
                if "def execute(" in code:
                    exec(code, env)
                    # Replace only the model factory. Leave the notebook runner intact.
                    env["execute"].__kwdefaults__["factory"] = mock_model
                else:
                    exec(code, env)
            self.assertEqual(len(env["rows"]), 4200)
            self.assertEqual(len(env["fresh"]), 2400)
            self.assertEqual(sorted(env["stats"]["changed_ordered_passages"].values()),
                             [0, 0, 600, 600, 600, 600])
            self.assertEqual(env["rows"][1]["reused_from"], "reference")
            self.assertIsNone(env["rows"][2]["reused_from"])

    def test_resume_and_corruption(self):
        _, bundle = fixture()
        bundle["pairs"] = bundle["pairs"][:2]
        with tempfile.TemporaryDirectory() as tmp:
            folder, rows = execute(bundle, tmp, "mock", factory=mock_model)
            self.assertEqual(execute(bundle, tmp, "mock", factory=self.fail)[1], rows)
            path = folder / "pairs/0.json"
            path.write_bytes(path.read_bytes().replace(b"Mock [1]", b"edited"))
            with self.assertRaises(ValueError):
                execute(bundle, tmp, "mock", review=True)

    def test_missing_or_duplicate_point(self):
        _, b = fixture()
        for points in [b["points"][:-1], b["points"][:-1]+b["points"][:1]]:
            with self.assertRaises(ValueError):
                check_points(points, b["generation"])

    def test_reject_bad_padding_and_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "topk.npz"
            np.savez(path, workload_ids=[0], passage_rows=[[1, -1]], scores=[[0.3, -np.inf]])
            saved_rows(path, [0], 2)
            with self.assertRaises(ValueError):
                saved_rows(path, [1], 2)
            np.savez(path, workload_ids=[0], passage_rows=[[-1, 1]], scores=[[-np.inf, 0.3]])
            with self.assertRaises(ValueError):
                saved_rows(path, [0], 2)
