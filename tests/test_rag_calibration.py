import json
import tempfile
import unittest
from pathlib import Path

from src.config import REPO_ROOT
from src.rag.calibration import RATERS, compare, read_labels
from src.rag.judge_v2 import pack, sha


def packet(name):
    path = REPO_ROOT / "calibration" / f"{name}_50.html"
    html = path.read_text(encoding="utf8")
    return json.loads(html.split('id="payload">')[1].split("</script>")[0])


class CalibrationTests(unittest.TestCase):
    def test_identical_unlabelled_assignments(self):
        pages = []
        for name in RATERS:
            item = packet(name)
            self.assertEqual(item["reviewer"], name)
            self.assertEqual(set(item), {"pages", "reviewer", "id", "original", "rules"})
            self.assertEqual(set(item["pages"]), {"agreement", "correctness"})
            mapping = {}
            for metric, entries in item["pages"].items():
                self.assertEqual(len(entries), 25)
                for row in entries:
                    keys = {"question", "A", "B"} if metric == "agreement" else {
                        "question", "candidate", "evidence"}
                    self.assertEqual(set(row["data"]), keys)
                    self.assertNotIn(row["id"], mapping)
                    mapping[row["id"]] = (metric, row["data"])
            self.assertEqual(item["id"], sha(pack([item["original"], mapping, item["rules"]])))
            pages.append(mapping)
        self.assertEqual(*pages)
        self.assertNotEqual(list(pages[0]), list(pages[1]))

    def test_private_exports_and_denominators(self):
        item = packet(RATERS[0])
        assignment = {r["id"]: m for m, rows in item["pages"].items() for r in rows}
        labels = {}
        with tempfile.TemporaryDirectory() as tmp:
            for name in RATERS:
                path = Path(tmp) / f"{name}_50_final.json"
                records = {f"{k}-{m}": {"rating": "1"} for k, m in assignment.items()}
                payload = dict(id=item["id"], reviewer=name, final=True, records=records)
                path.write_bytes(pack(payload))
                labels[name] = read_labels(tmp, name, item["id"], assignment)
                for change in ({"final": False}, {"id": "different"}, {"reviewer": "other"},
                               {"records": {}}, {"records": {**records, next(iter(records)): {"rating": "9"}}}):
                    path.write_bytes(pack({**payload, **change}))
                    with self.assertRaises(ValueError):
                        read_labels(tmp, name, item["id"], assignment)
        scores = {"sufficiency": 1, "grounding": 1, "correctness": 1, "agreement": 1}
        results = [dict(name=k, raw=scores, adjusted=scores) for k in assignment]
        stats, details = compare(labels, results, 0.8)
        self.assertEqual(len(details), 50)
        self.assertEqual(len(stats), 10)
        self.assertTrue(all(r["total"] == r["matches"] == 25 for r in stats))
