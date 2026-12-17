## What this PR does

<!-- One or two sentences. -->

**Step:** <!-- e.g. Step 6, per-role indexes -->
**Track:** <!-- R (Retrieval), G (Generation), or shared -->

## Changes

<!-- Files added or changed, and why. -->

## Decisions made

<!-- Anything a teammate should not re-decide. Each one is also added as a new row at the bottom of the TIMELINE.md Decision log. Write "None" if none. -->

## Results

<!-- Key numbers and the results/ files they come from. Write "None" if none. -->

## How it was tested

<!-- Commands run and their outcome. -->

## Checklist

- [ ] Branch is up to date with `main`
- [ ] `python -m unittest discover -s tests -v` passes
- [ ] New strategy code has a test that no forbidden passage is returned (or not applicable)
- [ ] Settings chosen on the development split only (or not applicable)
- [ ] No shared outputs were regenerated or overwritten (`--force` only on outputs created in this PR)
- [ ] All settings are in my own block of `configs/config.yaml`; no numbers hard-coded
- [ ] No data, vectors, indexes, archives, caches, secrets or private links committed
- [ ] Hand-off file formats (`results/answer_sample.csv`, `results/operating_points.json`) unchanged, or the change is agreed below
- [ ] `TIMELINE.md` updated: my Status tracker rows, Handover notes, new Decision log rows at the bottom, Open questions

## Open questions for the other teammate

<!-- Write "None" if none. -->
