# -*- coding: utf-8 -*-
"""Guard: a bundle that reports both readouts must store both per question.

Why this is a gate and not a note
---------------------------------
The readout diagnosis of 2026-11-29 could only be run on one experiment in this project,
because that was the only bundle that happened to keep per-question hits alongside per-question
log-likelihood. Every other bundle -- granularity, layer sweep, the class ablation -- stored
aggregates, so a question of the form "does this likelihood change reflect capability" could
not be asked of them after the fact.

A convention in a document would not have prevented that and will not prevent it again. This
module is the mechanical version: any bundle that publishes an accuracy number *and* a
likelihood number has to also publish the per-question arrays behind them, or it fails here.

What counts as "reports both"
-----------------------------
A payload is checked only if it carries an accuracy-like and a likelihood-like figure at the
top level or in its conditions. Bundles that report a single readout are left alone: they are
not making a claim that could be contaminated by the other.

Usage as a module:
    from readout_pair_guard import check_bundle
    problems = check_bundle(payload, "some_bundle.json")

Usage from the command line, over every published bundle:
    python readout_pair_guard.py --dir ../publish/quantscope/docs/evidence
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Keys that indicate a per-question array rather than an aggregate. Deliberately loose: the
# point is to catch bundles that store only means, not to dictate field naming.
PER_QUESTION_MARKERS = ("loglik", "log_likelihood", "hit", "correct_per_question", "margin")

# Keys whose presence means the bundle is stating an accuracy.
ACCURACY_MARKERS = ("accuracy", "correct", "hits", "acc")
# Keys whose presence means the bundle is stating a likelihood.
LIKELIHOOD_MARKERS = ("loglik", "log_likelihood", "mean_loglik", "nll")


def _walk_strings(node, path=""):
    """Yield (path, key) for every dict key anywhere in the payload."""
    if isinstance(node, dict):
        for k, v in node.items():
            yield path, k
            yield from _walk_strings(v, f"{path}.{k}" if path else k)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _walk_strings(v, f"{path}[{i}]")


def _is_per_question_array(node) -> bool:
    """A per-question array is a list of numbers comparable in length to a question count."""
    if not isinstance(node, list) or not node:
        return False
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in node):
        return False
    return len(node) >= 2


def _find_per_question_arrays(node, path=""):
    """Yield (path, kind) for lists that look like per-question data."""
    if isinstance(node, dict):
        for k, v in node.items():
            sub = f"{path}.{k}" if path else k
            if _is_per_question_array(v):
                low = k.lower()
                if any(m in low for m in ("loglik", "log_likelihood", "margin")):
                    yield sub, "loglik"
                elif any(m in low for m in ("hit", "correct")):
                    yield sub, "hits"
            yield from _find_per_question_arrays(v, sub)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            if isinstance(v, (dict, list)):
                yield from _find_per_question_arrays(v, f"{path}[{i}]")


# Bundles published before this rule existed. They keep their numbers and stay readable, but
# they are listed here so the gap is on the record rather than silently forgiven: each one
# reports an accuracy and a likelihood without the per-question arrays that would let a reader
# check whether the two moved on the same questions.
GRANDFATHERED = {
    "class_ablation_paired.json",
    "head_quantisation.json",
    "quant_ladder.json",
    "readout_diagnosis.json",
    "scoring_comparison.json",
    "untie_deployment.json",
}

# Grace period for bundles published while the rule was being introduced. Anything absent from
# GRANDFATHERED and absent from this set is held to the rule.
GRANDFATHERED_NOTE = (
    "published before the readout-pair rule; the per-question arrays were never stored and "
    "recomputing them would mean re-running the experiment")


def _declares_derivation(payload: dict) -> bool:
    """A derived bundle computes from another bundle's per-question data.

    `class_efficiency` is the case that forced this: it joins parameter counts against an
    ablation's outcomes, so it necessarily mentions accuracy and likelihood, but it holds no
    measurements of its own. Requiring it to duplicate 600 per-question values would be
    requiring the same bytes twice. What it must do instead is name where the data came from.
    """
    sources = payload.get("sources")
    if not isinstance(sources, dict) or not sources:
        return False
    derived = payload.get("derived_from") or payload.get("protocol", {}).get("derived_from")
    if derived:
        return True
    # Falling back to "its sources name another bundle in this repo" keeps older derivations
    # working without demanding a schema change.
    return any(str(k).endswith(".json") for k in sources)


def check_bundle(payload: dict, name: str = "<bundle>") -> list[str]:
    """Return a list of problems; empty means the bundle satisfies the rule."""
    keys = [k.lower() for _, k in _walk_strings(payload)]
    reports_accuracy = any(m in k for k in keys for m in ACCURACY_MARKERS)
    reports_likelihood = any(m in k for k in keys for m in LIKELIHOOD_MARKERS)

    if not (reports_accuracy and reports_likelihood):
        return []

    found = {"loglik": [], "hits": []}
    for path, kind in _find_per_question_arrays(payload):
        found[kind].append(path)

    problems = []
    bare = name.rsplit("/", 1)[-1]
    if _declares_derivation(payload) and not found["loglik"] and not found["hits"]:
        return [f"DERIVED {name}: computed from a named source bundle; carries no "
                f"measurements of its own"]

    if bare in GRANDFATHERED and not found["loglik"] and not found["hits"]:
        # Recorded, not enforced. The bundle is still reported as an exemption so a reader of
        # the check output can see how many conditions in this project predate the rule.
        return [f"EXEMPT {name}: {GRANDFATHERED_NOTE}"]

    if not found["loglik"]:
        problems.append(
            f"{name}: reports both accuracy and likelihood but stores no per-question "
            f"likelihood array; the two cannot be compared question by question")
    if not found["hits"]:
        problems.append(
            f"{name}: reports both accuracy and likelihood but stores no per-question hit "
            f"array; without it the likelihood cannot be checked against what changed")

    # If both exist, they should agree on length -- otherwise one is a different slice.
    if found["loglik"] and found["hits"]:
        lengths = set()
        for path, kind in _find_per_question_arrays(payload):
            node = payload
            for part in path.replace("]", "").split("."):
                if "[" in part:
                    key, idx = part.split("[")
                    node = node[key][int(idx)] if key else node[int(idx)]
                else:
                    node = node[part]
            lengths.add((kind, len(node)))
        ll_lens = {n for k, n in lengths if k == "loglik"}
        hit_lens = {n for k, n in lengths if k == "hits"}
        if ll_lens and hit_lens and not (ll_lens & hit_lens):
            problems.append(
                f"{name}: per-question likelihood lengths {sorted(ll_lens)} do not match "
                f"hit lengths {sorted(hit_lens)}; they may describe different question sets")

    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--strict", action="store_true",
                        help="fail on any problem; default reports and exits 0")
    args = parser.parse_args()

    directory = Path(args.dir)
    if not directory.is_dir():
        raise SystemExit(f"not a directory: {directory}")

    checked = compliant = 0
    failures: list[str] = []
    exempted: list[str] = []
    for path in sorted(directory.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 - report and continue
            failures.append(f"{path.name}: unreadable ({exc})")
            continue
        problems = check_bundle(payload, path.name)
        keys = [k.lower() for _, k in _walk_strings(payload)]
        reports_both = (any(m in k for k in keys for m in ACCURACY_MARKERS)
                        and any(m in k for k in keys for m in LIKELIHOOD_MARKERS))
        exemptions = [x for x in problems if x.startswith("EXEMPT")]
        real = [x for x in problems if not x.startswith("EXEMPT")]
        if reports_both:
            checked += 1
            if not problems:
                compliant += 1
        exempted.extend(exemptions)
        failures.extend(real)

    print(f"bundles reporting both readouts: {checked}")
    print(f"  with per-question pairs:      {compliant}")
    print(f"  grandfathered (recorded gap): {len(exempted)}")
    print(f"  problems:                     {len(failures)}")
    for problem in exempted:
        print(f"    {problem}")
    for problem in failures:
        print(f"    {problem}")

    if args.strict and failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
