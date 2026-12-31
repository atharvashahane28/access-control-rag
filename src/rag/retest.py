"""CPU correction layered over the immutable, fingerprinted Phi-4 2.1 run."""
from .frozen_retest import RULE_21, correctness_attempt, retest
from .frozen_retest import evaluate_retest as frozen_evaluate
from .judge_v2 import refusal


def bare_overcredit(answer, score):
    """Only numeric credits are invalid. Preserve U, missing and error states."""
    return refusal(answer) == "exact" and score in (1, 2, "1", "2")


def evaluate_retest(cases, links, rows):
    results = frozen_evaluate(cases, links, rows)
    for case, result in zip(cases, results, strict=True):
        if bare_overcredit(case["answer"], result["adjusted"]["correctness"]):
            result["adjusted"]["correctness"] = 0
            result["changed"].append("correctness")
    return results
