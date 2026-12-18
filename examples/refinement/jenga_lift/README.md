# Jenga post-lift decision

This suite asks whether `jenga_take_out` would enter its `dropped` branch immediately
after lifting. `continue` means the code would proceed to carry. Neither decision
establishes whether the block actually stayed in the fingers or reached the tower.

## Reproduce the comparison

Run from the DFC checkout with the offline refinement runner installed. This
example compares the skill in handoff episode 25 with a separate, frozen copy of
the later handoff code. It leaves the served checkout untouched.

```bash
repo="$HOME/cijntje-skills"
work="$(mktemp -d)"
mkdir "$work/candidate"
git -C "$repo" archive aae03f5 skills | tar -x -C "$work/candidate"
dfc refine --baseline "$repo" --revision 8f831fd4 \
  --candidate "$work/candidate" --suite examples/refinement/jenga_lift \
  --out "$work/report" \
  --hypothesis 'The revised width fallback continues at 44.9 mm and still detects empty fingers.'
```

This fixture uses the archived single-arm sweep implementation and supports
only historical revisions. Use [the current reset fixture](../wood_reset/README.md)
for the replacement library. Compare the two reports for each input. A protected loss case that now continues is a
regression. Review every unknown and avoid counting it as a success.

## Evidence and assumptions

- The development case reconstructs attempt 3 of episode 25 in
  `dfc/wooden_jenga_handoff_eval_wooden_jenga_handoff`. The original report
  recorded a drop at 44.9 mm for a nominal 50 mm grip. It did not preserve the
  earlier held width or post-lift gripper squeeze. The reported wrist load
  cannot substitute for gripper squeeze. The expected label is a hypothesis.
- Other cases are synthetic. Protected labels exercise retained and lost
  contact, disagreement between sensors, missing force, grip width adjustment
  and a changed squeeze setting. These labels assume fresh gripper force takes
  precedence over width. Review them independently before using them to promote
  a change.
- The probe reads the loaded skill source and evaluates its own threshold
  calculations and drop condition. It supplies readings only at that checkpoint.
  A stale signal is withheld. With no usable evidence for that revision the
  probe reports `unknown`, even if the full policy would continue.
- Commit `8f831fd4` drops the reconstructed case. The width-only revision
  `e426a61` and the later force-aware revision `aae03f5` both continue.
  That observation alone cannot establish the effect of the force check.

The probe supports the lift loop shared by these revisions. If that code moves
or gains new dependencies, review the extracted branch and update the probe
before comparing. Run `python -m pytest -q tests/test_lift_cases.py` with a
trusted current skill checkout to check the fixture and its intentionally
broken in-memory variant.
