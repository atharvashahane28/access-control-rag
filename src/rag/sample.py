"""Draw the fixed test sample from permissions alone, before reading outcomes."""
from random import Random

from src.config import load_config, set_seed
from src.organization import load_organization


def draw(workload, quotas, seed):
    rng = Random(seed)
    counts = {(level, kind): n for level, types in quotas.items() for kind, n in types.items()}
    groups = workload.groupby(["access_level", "question_type"])
    if set(groups.groups) != set(counts) or any(n <= 0 for n in counts.values()):
        raise ValueError("Provide a positive quota for every observed stratum")
    if not workload.workload_id.is_unique or workload.duplicated(["question_id", "user_id"]).any():
        raise ValueError("Duplicate workload row or question-user pair")

    # Give scarce strata first choice, then sample questions before users.
    cells = {key: group.sort_values("workload_id").groupby("question_id").workload_id.agg(list)
             for key, group in groups}
    used, selected = set(), []
    for key in sorted(cells, key=lambda k: (len(cells[k]), k)):
        candidates = sorted(set(cells[key].index) - used)
        if len(candidates) < counts[key]:
            raise ValueError(f"Too few unused questions for {key}")
        for question in rng.sample(candidates, counts[key]):
            selected.append(rng.choice(cells[key].at[question]))
            used.add(question)
    rng.shuffle(selected)
    cols = ["workload_id", "question_id", "user_id", "access_level", "question_type"]
    result = workload.set_index("workload_id").loc[selected].reset_index()[cols]
    result.insert(0, "sample_id", range(len(result)))
    return result


def expanded_sample(workload, cfg):
    """Reproduce the original draw, then fill remaining quotas from unused questions."""
    import pandas as pd

    settings = cfg["answer_sampling"]
    original = settings["original_quotas"]
    first = draw(workload, original, cfg["seed"])
    archive = cfg["paths"]["results_dir"] / "answer_sample_300.csv"
    if first.to_csv(index=False, lineterminator="\n").encode() != archive.read_bytes():
        raise ValueError("Original 300 assignments differ from the archived CSV")
    remaining = workload[~workload.question_id.isin(first.question_id)]
    extra = {level: {kind: count - original[level][kind] for kind, count in types.items()}
             for level, types in settings["quotas"].items()}
    second = draw(remaining, extra, cfg["seed"])
    second["sample_id"] += len(first)
    return pd.concat([first, second], ignore_index=True)


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    if cfg["dataset"]["split"] != "test":
        raise ValueError("The answer sample requires the test workload")
    workload = load_organization(cfg)["workload"]
    sample = expanded_sample(workload, cfg)
    target = cfg["paths"]["results_dir"] / "answer_sample.csv"
    content = sample.to_csv(index=False, lineterminator="\n")
    if target.exists():
        if target.read_text(encoding="utf8") != content:
            raise FileExistsError("Existing sample differs. Preserve it for review.")
    else:
        with target.open("x", encoding="utf8", newline="") as output:
            output.write(content)
    print(sample.groupby(["access_level", "question_type"]).size())
    print(sample.groupby("access_level").user_id.nunique(), "distinct users")
    print(sample.question_id.nunique(), "distinct questions")


if __name__ == "__main__":
    main()
