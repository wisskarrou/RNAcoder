"""Class-stratified subsampling of a nucleotide-pair dataset down to a target size.

Why this exists
---------------
The atom-contact nucleotide-pair datasets are far larger than the base-pair dataset they
are meant to be compared against: 4 457 749 pairs in
data/nucleotide_pairs_dataset_atomcontact4A_autoencoder_splits/ against 2 013 248 in
data/base_pairs_dataset_nr_5A/. Restricting both to the same RNAs (which
save_dataset_nucleotide_pairs_atomcontact4A.py already does, via
RNAcoder.constants.autoencoder_split_ids) equalises the *structures* but not the *samples*:
a nucleotide pair is any non-consecutive residue pair in all-atom contact, so there are
simply many more of them per RNA than there are annotated base pairs. Any "nucleotide
pairs vs base pairs" comparison run on the raw datasets therefore also compares 2.2x more
training samples per epoch, which is a confound.

This module cuts the nucleotide-pair dataset to the reference dataset's exact sample count
WITHOUT flattening the class structure the StratifiedQuotaSampler relies on. The class of a
pair is the same key sampler.py's build_sampler uses in mode="base_pairs":
``entry.get("sample_class", entry.get("LW"))`` -- the FR3D/geometric ``sample_class``
written by build_nucleotide_pair_sample_classes.compute_and_write_sample_classes when it is
present, falling back to the rnaglib ``LW`` label otherwise. Subsampling therefore has to
run AFTER the sample_class stage, which is why both build scripts call it last.

Strategies
----------
``proportional`` (default): every class keeps the same fraction target/total of its members,
so the class histogram is rescaled but its *shape* -- the relative balance between classes --
is exactly preserved. The dataset differs from the full one only in size, which is what makes
it a clean size-matched control. ``--subsample_min_per_class`` (default 1) keeps a class from
being rounded out of existence entirely, and the exact target is hit with a largest-remainder
adjustment.

``balanced``: water-filling. Every class gets an equal quota; classes smaller than the quota
keep all their members and their unused share is redistributed to the larger ones. This
*improves* balance rather than preserving it -- the dominant geom_cluster/LW=="" mass is
capped instead of scaled -- at the cost of no longer reflecting the natural nucleotide-pair
distribution. Offered because the training-time sampler does something similar anyway.

Under both strategies, pairs involving a modified residue are kept in full by default
(``--no-subsample_keep_modified`` to disable): they are rare and phase 1 of the
StratifiedQuotaSampler guarantees every one of them appears in every epoch, so losing them to
a random draw would cost more than it saves. They are counted against their own class quota,
so keeping them does not inflate the total.

Matching the splits, not just the total
--------------------------------------
Matching only the grand total is not enough, because train.py splits at the RNA level
(70/10/20 by RNA *count*, not by sample count) and the two datasets' RNAs are not the same
size. Measured on the datasets as built: base_pairs_dataset_nr_5A puts 65.7% of its samples
in train and the nucleotide-pair dataset 66.4%, so a total-matched dataset would still not
train on the same number of pairs as the reference.
``match_splits`` (the default) therefore gives each split its own target, taken from the
reference's own split, so train, val and test each match sample-for-sample and the total
matches as their sum. That is what makes the comparison apples-to-apples -- and what brings
the per-epoch cost down to the reference's, since train is what the autoencoder grinds
through every epoch.

What it writes
--------------
Nothing in the dataset is modified. The selection is written to a single file inside the
dataset folder (``pair_subset.txt`` by default), listing the selected pair names one per line
under ``[train]``/``[val]``/``[test]`` section headers -- the same sections format train.py's
``_load_splits_file`` already parses, holding pair names rather than RNA names. Training reads
it with ``--pair_subset_file`` and simply never looks at the pairs that are not in it: the .pt
bundles, bidict.json and sampling_index.json all stay exactly as they are. A sibling
``pair_subset_report.json`` records the per-split and per-class counts.

Keeping it out-of-band rather than deleting files means a different target is one more file
away, the full dataset stays available to anything else that uses it, and the whole stage costs
one file write instead of millions of unlinks.

The file carries the split as well as the selection, which it has to: the blocks are cut at
cumulative sample counts, not at train.py's 70/10/20 of the RNA *list*, so training cannot
re-derive them. ``--dry_run`` prints the full plan and writes nothing.

Usage (standalone, on an already-built dataset):
    python src/RNAcoder/subsample_nucleotide_pairs.py \\
        --dataset_path data/nucleotide_pairs_dataset_atomcontact4A_autoencoder_splits \\
        --match_dataset data/base_pairs_dataset_nr_5A \\
        --dry_run
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

PAIR_SUBSET_NAME = "pair_subset.txt"

# sample_class labels that only build_nucleotide_pair_sample_classes' own FR3D run can
# produce -- the "backbone" (BPh), "sugar_ribose" (BR) and "sO" categories rnaglib's graph
# construction never requests. They exist only for structures whose raw CIF was cached at
# ~/.rnaglib/structures/ when that pass ran; pairs of any other structure fall through to a
# geom_cluster_<k> label instead. Coverage therefore collapses over the newest depositions
# (measured: ~60% of RNAs up to 8ywh carry such a label, 12.9% of the 9* entries, 0% from
# 9kby on), which an alphabetically ordered split turns into a train/test label shift -- the
# same physical contact is "BR" in one split and "geom_cluster_k" in another. Splitting
# within annotation strata makes that mix identical across splits; see annotated_rnas.
_FR3D_EXTRA_LABEL = re.compile(r"^(BR|BPh|n?s[35]O[P235]?[0-9']*)$")

# train.py's build_datasets defaults -- the split this subsampling has to reproduce.
DEFAULT_VAL_SPLIT = 0.1
DEFAULT_TEST_SPLIT = 0.2


# ----------------------------------------------------------------------------------
# target size
# ----------------------------------------------------------------------------------

def count_dataset_samples(dataset_path: str | Path) -> int:
    """Number of samples in a built dataset, read from its bidict.json.

    :param dataset_path: Dataset folder containing bidict.json.
    :returns: Number of entries in that dataset.
    """
    with open(Path(dataset_path) / "bidict.json") as f:
        return len(json.load(f))


def annotated_rnas(sampling_index: dict[str, dict]) -> set[str]:
    """RNAs carrying at least one FR3D-only ``sample_class`` label.

    Used as a split stratum so every split gets the same proportion of structures whose
    contacts were labelled by FR3D versus by geometric clustering.

    Note this cannot distinguish "no cached CIF" from "genuinely has no base-ribose,
    base-phosphate or sugar-O contact", which a small structure may legitimately lack. It
    does not need to: what is being equalised across splits is the observable label mix.

    :param sampling_index: The dataset's sampling_index.json, already loaded.
    :returns: The set of RNA names with at least one such label.
    """
    out: set[str] = set()
    for name, entry in sampling_index.items():
        if _FR3D_EXTRA_LABEL.match(entry.get("sample_class") or ""):
            out.add(name.split(".")[0])
    return out


def rule_split_rnas(
    names,
    val_split: float = DEFAULT_VAL_SPLIT,
    test_split: float = DEFAULT_TEST_SPLIT,
) -> dict[str, list[str]]:
    """Reproduce train.py's RNA-level train/val/test split for a set of pair names.

    Same rule as build_datasets: group pairs by their RNA (the PDB-ID prefix), order the RNAs
    by their lexicographically smallest pair name, then take the first 70% / next 10% /
    last 20% of the *RNA list*.

    :param names: All pair names of a dataset.
    :param val_split: Fraction of RNAs in validation (train.py's --val_split).
    :param test_split: Fraction of RNAs in test (train.py's --test_split).
    :returns: ``{"train": [rna, ...], "val": [...], "test": [...]}``.
    """
    groups: dict[str, list[str]] = defaultdict(list)
    for name in names:
        groups[name.split(".")[0]].append(name)
    ordered = sorted(groups, key=lambda rna: min(groups[rna]))
    n = len(ordered)
    n_test = max(1, int(n * test_split)) if test_split > 0.0 else 0
    n_val = max(1, int(n * val_split)) if val_split > 0.0 else 0
    n_train = n - n_val - n_test
    return {
        "train": ordered[:n_train],
        "val": ordered[n_train:n_train + n_val],
        "test": ordered[n_train + n_val:],
    }


def sample_proportional_split_rnas(
    names,
    split_targets: dict[str, int],
    strata_of=None,
) -> dict[str, list[str]]:
    """Split the RNAs into three contiguous blocks sized by SAMPLE count, not RNA count.

    train.py's own rule cuts the RNA list at 70/10/20 of its *length*, which says nothing about
    how many pairs land in each split: when it leaves a split with fewer pairs than the
    reference dataset holds there, a per-split match on that rule is arithmetically impossible.
    Here the same canonically
    ordered RNA list (ordered by each RNA's lexicographically smallest pair name, exactly as
    train.py orders it) is cut at the *cumulative sample* fractions implied by the targets, so
    each block holds at least its target and the class-stratified draw can then cut it down to
    the target exactly. Splits stay contiguous in that order and RNA-disjoint, so no pair of one
    RNA ever straddles two splits.

    :param names: All pair names of the dataset being subsampled.
    :param split_targets: ``{"train": n, "val": n, "test": n}`` -- the reference's per-split
        sample counts.
    :param strata_of: Optional ``rna -> stratum`` callable. When given, the cut is made inside
        each stratum and the results merged, so every split holds the same proportion of each
        stratum. Without it a single contiguous block per split can segregate a stratum
        entirely, which is what happened with FR3D-annotated vs geometrically-labelled ones.
    :returns: ``{"train": [rna, ...], "val": [...], "test": [...]}`` covering every RNA.
    :raises ValueError: if the dataset holds fewer samples than the targets sum to.
    """
    if strata_of is not None:
        per_stratum: dict[str, list[str]] = defaultdict(list)
        for name in names:
            per_stratum[strata_of(name.split(".")[0])].append(name)
        merged: dict[str, list[str]] = {"train": [], "val": [], "test": []}
        total = sum(len(v) for v in per_stratum.values())
        for stratum in sorted(per_stratum):
            block = per_stratum[stratum]
            scaled = {k: max(1, int(round(v * len(block) / total))) for k, v in split_targets.items()}
            for split, rnas in sample_proportional_split_rnas(block, scaled).items():
                merged[split].extend(rnas)
        return merged

    groups: dict[str, list[str]] = defaultdict(list)
    for name in names:
        groups[name.split(".")[0]].append(name)
    ordered = sorted(groups, key=lambda rna: min(groups[rna]))
    sizes = {rna: len(members) for rna, members in groups.items()}
    total = sum(sizes.values())
    wanted = sum(split_targets.values())
    if total < wanted:
        raise ValueError(
            f"dataset holds {total} samples but the targets sum to {wanted} -- subsampling can "
            f"only cut, not add."
        )

    order = ("train", "val", "test")
    # Each block gets its target's share of everything available, so block >= target by
    # construction (share_i * total >= share_i * wanted = target_i).
    budgets = {split: split_targets[split] / wanted * total for split in order}

    out: dict[str, list[str]] = {split: [] for split in order}
    cursor = 0
    for position, split in enumerate(order):
        if position == len(order) - 1:
            out[split] = ordered[cursor:]
            break
        filled = 0
        while cursor < len(ordered) and filled < budgets[split]:
            rna = ordered[cursor]
            out[split].append(rna)
            filled += sizes[rna]
            cursor += 1

    # A single oversized RNA straddling a boundary can leave a block just short; hand it back
    # RNAs from whichever neighbour has the most to spare.
    available = {split: sum(sizes[rna] for rna in rnas) for split, rnas in out.items()}
    for split in order:
        while available[split] < split_targets[split]:
            donor = max(
                (other for other in order if other != split),
                key=lambda other: available[other] - split_targets[other],
            )
            if available[donor] - split_targets[donor] <= 0 or not out[donor]:
                raise ValueError(
                    f"cannot give split '{split}' its {split_targets[split]} samples without "
                    f"starving another split -- the reference is too large for this dataset."
                )
            # Move the RNA closest to the shared boundary so the blocks stay contiguous.
            moved = out[donor].pop(0 if order.index(donor) > order.index(split) else -1)
            out[split].append(moved)
            available[split] += sizes[moved]
            available[donor] -= sizes[moved]

    return {split: sorted(rnas, key=lambda rna: min(groups[rna])) for split, rnas in out.items()}


def split_sample_counts(
    names,
    val_split: float = DEFAULT_VAL_SPLIT,
    test_split: float = DEFAULT_TEST_SPLIT,
) -> dict[str, int]:
    """Number of samples train.py's split puts in each of train/val/test.

    :param names: All pair names of a dataset.
    :param val_split: See :func:`rule_split_rnas`.
    :param test_split: See :func:`rule_split_rnas`.
    :returns: ``{"train": n, "val": n, "test": n}``.
    """
    per_rna: dict[str, int] = defaultdict(int)
    for name in names:
        per_rna[name.split(".")[0]] += 1
    splits = rule_split_rnas(names, val_split, test_split)
    return {split: sum(per_rna[rna] for rna in rnas) for split, rnas in splits.items()}


def reference_split_targets(
    reference_path: str | Path,
    val_split: float = DEFAULT_VAL_SPLIT,
    test_split: float = DEFAULT_TEST_SPLIT,
) -> dict[str, int]:
    """Per-split sample counts of the dataset being matched, from its bidict.json.

    :param reference_path: The reference dataset folder (e.g. base_pairs_dataset_nr_5A).
    :param val_split: See :func:`rule_split_rnas`.
    :param test_split: See :func:`rule_split_rnas`.
    :returns: ``{"train": n, "val": n, "test": n}`` -- the targets to hit split by split.
    """
    with open(Path(reference_path) / "bidict.json") as f:
        return split_sample_counts(json.load(f).keys(), val_split, test_split)


def write_splits_file(path: Path, splits: dict[str, list[str]]) -> None:
    """Write an RNA split assignment in train.py's --splits_file format.

    :param path: File to write.
    :param splits: ``{"train": [...], "val": [...], "test": [...]}``.
    """
    lines: list[str] = []
    for split in ("train", "val", "test"):
        rnas = splits.get(split, [])
        if rnas:
            lines.append(f"[{split}]")
            lines.extend(rnas)
    path.write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------------
# quotas
# ----------------------------------------------------------------------------------

def compute_class_quotas(
    class_counts: dict[str, int],
    target: int,
    strategy: str = "proportional",
    min_per_class: int = 1,
) -> dict[str, int]:
    """How many samples of each class to keep so the totals sum to exactly *target*.

    :param class_counts: Class label -> number of available samples.
    :param target: Total number of samples to keep.
    :param strategy: ``"proportional"`` (preserve the class histogram's shape) or
        ``"balanced"`` (equal quota per class, water-filled).
    :param min_per_class: Floor applied per class under ``"proportional"`` (capped by what
        the class actually has), so rounding cannot delete a rare class outright.
    :returns: Class label -> number of samples to keep. Sums to ``min(target, total)``.
    """
    total = sum(class_counts.values())
    if target >= total:
        return dict(class_counts)
    if target <= 0:
        raise ValueError(f"target must be positive, got {target}")

    if strategy == "balanced":
        quotas: dict[str, int] = {}
        remaining = target
        for label in sorted(class_counts, key=lambda c: (class_counts[c], c)):
            share = remaining // max(1, (len(class_counts) - len(quotas)))
            quotas[label] = min(class_counts[label], share)
            remaining -= quotas[label]
        # Water-filling can leave a remainder when every class hit its ceiling early;
        # hand it back to the classes that still have headroom, largest first.
        for label in sorted(class_counts, key=lambda c: -class_counts[c]):
            if remaining <= 0:
                break
            headroom = class_counts[label] - quotas[label]
            take = min(headroom, remaining)
            quotas[label] += take
            remaining -= take
        return quotas

    if strategy != "proportional":
        raise ValueError(f"unknown strategy '{strategy}' (expected 'proportional' or 'balanced')")

    ratio = target / total
    quotas = {}
    remainders = {}
    for label, count in class_counts.items():
        exact = count * ratio
        floor_k = int(exact)
        quotas[label] = min(count, max(min(min_per_class, count), floor_k))
        remainders[label] = exact - floor_k

    # Largest-remainder adjustment to land on the target exactly. The min_per_class floor
    # can push the sum above the target, in which case we take back from the classes that
    # got the most, never below their floor.
    diff = target - sum(quotas.values())
    if diff > 0:
        for label in sorted(remainders, key=lambda c: (-remainders[c], c)):
            if diff <= 0:
                break
            if quotas[label] < class_counts[label]:
                quotas[label] += 1
                diff -= 1
        while diff > 0:  # every class at its ceiling except the big ones; spread the rest
            progressed = False
            for label in sorted(class_counts, key=lambda c: -class_counts[c]):
                if diff <= 0:
                    break
                if quotas[label] < class_counts[label]:
                    quotas[label] += 1
                    diff -= 1
                    progressed = True
            if not progressed:
                break
    elif diff < 0:
        for label in sorted(class_counts, key=lambda c: -class_counts[c]):
            if diff >= 0:
                break
            floor_k = min(min_per_class, class_counts[label])
            take = min(quotas[label] - floor_k, -diff)
            if take > 0:
                quotas[label] -= take
                diff += take
        if diff < 0:
            # The per-class floors alone already exceed the target -- only possible when the
            # target is smaller than the number of classes, in which case the floor cannot be
            # honoured for every class and the largest ones give way entirely.
            for label in sorted(class_counts, key=lambda c: -class_counts[c]):
                if diff >= 0:
                    break
                take = min(quotas[label], -diff)
                if take > 0:
                    quotas[label] -= take
                    diff += take
    return quotas


# ----------------------------------------------------------------------------------
# selection
# ----------------------------------------------------------------------------------

def _class_of(entry: dict) -> str | None:
    """Class label of one sampling_index entry, matching sampler.py's build_sampler."""
    return entry.get("sample_class", entry.get("LW"))


def _select_subset(
    sampling_index: dict[str, dict],
    names: list[str],
    target: int,
    strategy: str,
    min_per_class: int,
    keep_modified: bool,
    rng: random.Random,
) -> tuple[set[str], dict, dict]:
    """Class-stratified draw of *target* names out of *names*.

    :returns: ``(kept, per_class_report, counters)`` where counters carries the entries with
        no class label and the modified pairs kept above their class quota.
    """
    by_class: dict[str, list[str]] = defaultdict(list)
    unclassified = 0
    for name in names:
        label = _class_of(sampling_index[name])
        if label is None:
            unclassified += 1
        else:
            by_class[label].append(name)

    class_counts = {label: len(members) for label, members in by_class.items()}
    quotas = compute_class_quotas(class_counts, target, strategy, min_per_class)

    keep: set[str] = set()
    per_class: dict[str, dict] = {}
    forced_over_quota = 0
    for label in sorted(by_class):
        members = sorted(by_class[label])
        quota = quotas[label]
        if keep_modified:
            modified = [n for n in members if sampling_index[n].get("is_modified")]
            others = [n for n in members if not sampling_index[n].get("is_modified")]
        else:
            modified, others = [], members

        chosen = list(modified)
        if len(chosen) > quota:
            # More modified pairs in this class than its quota: keeping them all overshoots
            # the target slightly. Rare, and losing guaranteed-every-epoch samples is worse.
            forced_over_quota += len(chosen) - quota
        else:
            remaining = quota - len(chosen)
            if remaining >= len(others):
                chosen.extend(others)
            else:
                chosen.extend(rng.sample(others, remaining))
        keep.update(chosen)
        per_class[label] = {
            "before": len(members),
            "after": len(chosen),
            "modified_before": len(modified),
        }

    counters = {"unclassified_dropped": unclassified, "modified_kept_over_quota": forced_over_quota}
    return keep, per_class, counters


def select_names_to_keep(
    sampling_index: dict[str, dict],
    target: int | None = None,
    strategy: str = "proportional",
    min_per_class: int = 1,
    keep_modified: bool = True,
    seed: int = 0,
    split_targets: dict[str, int] | None = None,
    splits: dict[str, list[str]] | None = None,
) -> tuple[set[str], dict]:
    """Choose which pair names survive the subsampling.

    With *split_targets*, the draw runs independently inside each of train/val/test so every
    split matches the reference's own split sample-for-sample; otherwise a single draw over the
    whole dataset hits *target*.

    :param sampling_index: The dataset's sampling_index.json, already loaded.
    :param target: Total number of samples to keep. Required unless *split_targets* is given.
    :param strategy: See :func:`compute_class_quotas`.
    :param min_per_class: See :func:`compute_class_quotas`.
    :param keep_modified: Keep every pair involving a modified residue, charged against its
        own class quota (phase 1 of the StratifiedQuotaSampler needs all of them).
    :param seed: Seed of the per-class draw, so a rerun selects the same samples.
    :param split_targets: ``{"train": n, "val": n, "test": n}`` to match split by split.
    :param splits: The RNA-level split to use with *split_targets*, as returned by
        :func:`rule_split_rnas`.
    :returns: ``(names_to_keep, report)``.
    """
    rng = random.Random(seed)
    keep: set[str] = set()
    report: dict = {
        "strategy": strategy,
        "seed": seed,
        "min_per_class": min_per_class,
        "keep_modified": keep_modified,
        "total_before": len(sampling_index),
        "unclassified_dropped": 0,
        "modified_kept_over_quota": 0,
    }

    if split_targets is None:
        if target is None:
            raise ValueError("select_names_to_keep needs either target or split_targets")
        keep, per_class, counters = _select_subset(
            sampling_index, list(sampling_index), target, strategy, min_per_class,
            keep_modified, rng,
        )
        report.update(counters)
        report["target"] = target
        report["n_classes"] = len(per_class)
        report["per_class"] = per_class
    else:
        if splits is None:
            raise ValueError("split_targets requires the matching splits")
        split_of = {rna: split for split, rnas in splits.items() for rna in rnas}
        names_by_split: dict[str, list[str]] = defaultdict(list)
        for name in sampling_index:
            split = split_of.get(name.split(".")[0])
            if split is not None:
                names_by_split[split].append(name)

        report["target"] = sum(split_targets.values())
        report["split_targets"] = dict(split_targets)
        report["per_split"] = {}
        report["per_class"] = {}
        for split in ("train", "val", "test"):
            names = names_by_split.get(split, [])
            split_target = split_targets.get(split, 0)
            if split_target > len(names):
                raise ValueError(
                    f"split '{split}' only has {len(names)} samples but the reference puts "
                    f"{split_target} there -- subsampling can only cut, not add. Match a "
                    f"smaller reference, or pass match_splits=False to match the total only."
                )
            split_keep, per_class, counters = _select_subset(
                sampling_index, names, split_target, strategy, min_per_class, keep_modified, rng,
            )
            keep.update(split_keep)
            report["unclassified_dropped"] += counters["unclassified_dropped"]
            report["modified_kept_over_quota"] += counters["modified_kept_over_quota"]
            report["per_split"][split] = {
                "rnas": len(splits[split]),
                "before": len(names),
                "after": len(split_keep),
                "target": split_target,
            }
            for label, counts in per_class.items():
                merged = report["per_class"].setdefault(
                    label, {"before": 0, "after": 0, "modified_before": 0})
                for key in merged:
                    merged[key] += counts[key]
        report["n_classes"] = len(report["per_class"])

    report["total_after"] = len(keep)
    return keep, report


# ----------------------------------------------------------------------------------
# writing the selection
# ----------------------------------------------------------------------------------

def write_pair_selection(
    dataset_path: str | Path,
    target: int | None = None,
    strategy: str = "proportional",
    min_per_class: int = 1,
    keep_modified: bool = True,
    seed: int = 0,
    dry_run: bool = False,
    reference_path: str | Path | None = None,
    match_splits: bool = True,
    val_split: float = DEFAULT_VAL_SPLIT,
    test_split: float = DEFAULT_TEST_SPLIT,
    output_name: str = PAIR_SUBSET_NAME,
) -> dict:
    """Write the size-matched train/val/test pair selection for a built dataset.

    Nothing in the dataset is modified: the .pt bundles, bidict.json and sampling_index.json
    are left exactly as they are, and the selection lands in a single file that train.py reads
    through ``--pair_subset_file``. That keeps every target re-tunable (just write another
    file), keeps the full dataset available for anything else that uses it, and costs one file
    write instead of millions of unlinks.

    :param dataset_path: Dataset folder to write the selection for.
    :param target: Total number of samples to select. Used when split matching is off.
    :param strategy: See :func:`compute_class_quotas`.
    :param min_per_class: See :func:`compute_class_quotas`.
    :param keep_modified: See :func:`select_names_to_keep`.
    :param seed: See :func:`select_names_to_keep`.
    :param dry_run: Print the plan and return the report without writing anything.
    :param reference_path: Dataset whose per-split sample counts are the targets. Required for
        split matching.
    :param match_splits: Match train/val/test one by one rather than the grand total only.
    :param val_split: train.py's --val_split, so the reference's split is read the way training
        would compute it.
    :param test_split: train.py's --test_split.
    :param output_name: Name of the selection file written inside the dataset folder.
    :returns: The report dict (also written next to the selection unless dry_run).
    """
    dataset_path = Path(dataset_path)
    with open(dataset_path / "sampling_index.json") as f:
        sampling_index = json.load(f)
    with open(dataset_path / "bidict.json") as f:
        bidict_map = json.load(f)

    total = len(bidict_map)
    splits = None
    split_targets = None
    if match_splits:
        if reference_path is None:
            raise ValueError("match_splits needs a reference_path to take per-split targets from")
        split_targets = reference_split_targets(reference_path, val_split, test_split)
        annotated = annotated_rnas(sampling_index)
        splits = sample_proportional_split_rnas(
            bidict_map.keys(), split_targets,
            strata_of=lambda rna: "fr3d" if rna in annotated else "geom",
        )
        target = sum(split_targets.values())
    if target is None:
        raise ValueError("write_pair_selection needs either target or match_splits + reference_path")
    if target > total:
        raise ValueError(
            f"dataset holds {total} samples but the target is {target} -- a selection can only "
            f"leave samples out, not add them."
        )

    keep, report = select_names_to_keep(
        sampling_index, target, strategy=strategy, min_per_class=min_per_class,
        keep_modified=keep_modified, seed=seed,
        split_targets=split_targets, splits=splits,
    )

    print(f">>> Selecting {report['total_after']} of {report['total_before']} pairs in "
          f"{dataset_path.name} (strategy '{strategy}', {report['n_classes']} classes)")
    if split_targets is not None:
        print(f"    split-matched against {Path(reference_path).name} "
              f"(val_split={val_split}, test_split={test_split}):")
        for split, counts in report["per_split"].items():
            print(f"      {split:<6} {counts['rnas']:>5} RNAs  {counts['before']:>9} available "
                  f"-> {counts['after']:>9} selected  (target {counts['target']})")
    if report["unclassified_dropped"]:
        print(f"    {report['unclassified_dropped']} entries had neither sample_class nor LW "
              f"and were left out (sampler.py skips them too)")
    if report["modified_kept_over_quota"]:
        print(f"    {report['modified_kept_over_quota']} modified-residue pairs kept above "
              f"their class quota (keep_modified=True)")
    for label, counts in sorted(report["per_class"].items(), key=lambda kv: -kv[1]["before"])[:10]:
        print(f"    {label:<24} {counts['before']:>9} -> {counts['after']:>9}")

    if dry_run:
        print(">>> Dry run: nothing written.")
        return report

    # The selection file carries the split itself, one pair name per line under [train]/[val]/
    # [test] -- the same sections format train.py's _load_splits_file already parses.
    selection: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    if splits is not None:
        split_of = {rna: split for split, rnas in splits.items() for rna in rnas}
        for name in bidict_map:
            if name in keep:
                selection[split_of[name.split(".")[0]]].append(name)
    else:
        selection["train"] = [name for name in bidict_map if name in keep]

    output_path = dataset_path / output_name
    write_splits_file(output_path, selection)
    print(f">>> Wrote {output_path} ({sum(len(v) for v in selection.values())} pair names) -- "
          f"pass it to train.py as --pair_subset_file {output_path}")
    report["pair_subset_file"] = str(output_path)

    report_path = dataset_path / (Path(output_name).stem + "_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f">>> Wrote {report_path}")
    return report


def _names_by_split(names, splits: dict[str, list[str]]) -> dict[str, list[str]]:
    """Group pair names by the split their RNA was assigned to."""
    split_of = {rna: split for split, rnas in splits.items() for rna in rnas}
    out: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for name in names:
        out[split_of[name.split(".")[0]]].append(name)
    return out


def add_subsample_args(parser: argparse.ArgumentParser, default_match_dataset: str) -> None:
    """Add the subsampling options to a dataset-building script's parser.

    :param parser: The build script's argument parser.
    :param default_match_dataset: Repo-relative path of the base-pair dataset this build is
        size-matched against by default.
    """
    parser.add_argument("--subsample_match_dataset", type=str, default=default_match_dataset,
                        help="Write a training selection sized to this reference dataset's "
                             "sample count (read from its bidict.json), so the two are "
                             "size-matched. Set to '' to skip writing one.")
    parser.add_argument("--subsample_target_size", type=int, default=None,
                        help="Explicit target sample count, overriding --subsample_match_dataset.")
    parser.add_argument("--subsample_strategy", type=str, default="proportional",
                        choices=["proportional", "balanced"],
                        help="'proportional' preserves the class histogram's shape; "
                             "'balanced' water-fills an equal quota per class.")
    parser.add_argument("--subsample_min_per_class", type=int, default=1,
                        help="Floor per class under 'proportional', so rounding cannot "
                             "delete a rare class outright.")
    parser.add_argument("--subsample_keep_modified", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Keep every modified-residue pair (phase 1 of the "
                             "StratifiedQuotaSampler guarantees them every epoch).")
    parser.add_argument("--subsample_match_splits", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Match train/val/test one by one (each split gets the reference's "
                             "own count) instead of only the grand total, so the number of "
                             "pairs the autoencoder actually trains on matches too.")
    parser.add_argument("--subsample_val_split", type=float, default=DEFAULT_VAL_SPLIT,
                        help="train.py's --val_split, so the split reproduced here is the one "
                             "training will use.")
    parser.add_argument("--subsample_test_split", type=float, default=DEFAULT_TEST_SPLIT,
                        help="train.py's --test_split.")
    parser.add_argument("--subsample_seed", type=int, default=0,
                        help="Seed of the per-class draw.")
    parser.add_argument("--subsample_output_name", type=str, default=PAIR_SUBSET_NAME,
                        help="Name of the selection file written inside the dataset folder.")
    parser.add_argument("--skip_subsample", action="store_true",
                        help="Build the dataset without writing a training selection for it.")


def resolve_reference_path(args, repo_root: Path) -> Path | None:
    """The reference dataset folder the --subsample_* args point at, or None.

    :param args: Parsed args carrying the options :func:`add_subsample_args` added.
    :param repo_root: Root the reference path is relative to.
    :returns: The reference dataset folder, or None when subsampling is disabled or driven by
        an explicit --subsample_target_size instead.
    """
    if getattr(args, "skip_subsample", False) or not args.subsample_match_dataset:
        return None
    reference = Path(args.subsample_match_dataset)
    return reference if reference.is_absolute() else repo_root / reference


def resolve_target(args, repo_root: Path) -> int | None:
    """Target sample count implied by the --subsample_* args, or None if disabled."""
    if getattr(args, "skip_subsample", False):
        return None
    if args.subsample_target_size is not None:
        return args.subsample_target_size
    if not args.subsample_match_dataset:
        return None
    reference = Path(args.subsample_match_dataset)
    if not reference.is_absolute():
        reference = repo_root / reference
    return count_dataset_samples(reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset_path", type=str, required=True,
                        help="Nucleotide-pair dataset folder to write a selection for "
                             "(the dataset itself is never modified).")
    parser.add_argument("--match_dataset", type=str,
                        default="data/base_pairs_dataset_nr_5A",
                        help="Reference dataset whose sample count is the target.")
    parser.add_argument("--target_size", type=int, default=None,
                        help="Explicit target sample count, overriding --match_dataset.")
    parser.add_argument("--strategy", type=str, default="proportional",
                        choices=["proportional", "balanced"])
    parser.add_argument("--min_per_class", type=int, default=1)
    parser.add_argument("--keep_modified", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--match_splits", action=argparse.BooleanOptionalAction, default=True,
                        help="Match train/val/test one by one instead of the grand total only, "
                             "so the number of pairs the autoencoder actually trains on "
                             "matches too. The selection file carries the resulting split.")
    parser.add_argument("--val_split", type=float, default=DEFAULT_VAL_SPLIT)
    parser.add_argument("--test_split", type=float, default=DEFAULT_TEST_SPLIT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_name", type=str, default=PAIR_SUBSET_NAME,
                        help="Name of the selection file written inside the dataset folder.")
    parser.add_argument("--dry_run", action="store_true",
                        help="Print the plan and write nothing.")
    args = parser.parse_args()

    match_splits = args.match_splits and args.target_size is None
    if args.match_splits and args.target_size is not None:
        print(">>> --target_size overrides --match_splits: matching the grand total only.")

    target = args.target_size
    if target is None and not match_splits:
        target = count_dataset_samples(args.match_dataset)
        print(f">>> Target {target} samples, matched from {args.match_dataset}")

    write_pair_selection(
        dataset_path=args.dataset_path,
        target=target,
        strategy=args.strategy,
        min_per_class=args.min_per_class,
        keep_modified=args.keep_modified,
        seed=args.seed,
        dry_run=args.dry_run,
        reference_path=args.match_dataset if match_splits else None,
        match_splits=match_splits,
        val_split=args.val_split,
        test_split=args.test_split,
        output_name=args.output_name,
    )


if __name__ == "__main__":
    main()
