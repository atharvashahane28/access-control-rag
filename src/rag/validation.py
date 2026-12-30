"""Structural checks for generated answers. Never rewrite model output."""
import re


def validate_answer(answer, passage_count, reached_limit=False):
    text = answer.strip()
    refusal = "Insufficient evidence."
    abstained = bool(re.match(r"^insufficient evidence\b", text, re.I))
    flags = []
    if reached_limit:
        flags.append("possible_truncation")
    if abstained and text != refusal:
        flags.append("abstention_format")
    if not passage_count and not abstained:
        flags.append("empty_context_answer")
    refs = []
    for group in re.findall(r"\[([^\[\]]*)\]", text):
        if re.fullmatch(r"\s*[0-9]+(?:\s*,\s*[0-9]+)*\s*", group):
            refs.extend(int(item) for item in group.split(","))
        elif re.search(r"\d", group):
            flags.append("malformed_citation")
    if any(i < 1 or i > passage_count for i in refs):
        flags.append("citation_out_of_range")
    if not refs and not abstained:
        flags.append("missing_citation")
    return dict(abstained=abstained, citations=refs, flags=flags)
