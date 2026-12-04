"""
Build a precomputed PDB → (structure title, RNA type) mapping, once for all.

Instead of querying the RCSB PDB GraphQL API every time an interactive UMAP is
generated (see ``visualize_latent_space_interactive.py``), this script hits
RCSB **once** to enumerate every RNA-containing entry in the whole PDB, fetches
each entry's title / keywords / polymer descriptions, classifies it into a single
**RNA-type** label, and stores the result as a compact JSON file.

The interactive visualisations then load that JSON offline (no network) via
``load_rna_type_mapping``.

Taxonomy note (issue #2):
    The label set is homogeneous — only *RNA types* (mRNA, rRNA, tRNA, snRNA,
    snoRNA, riboswitch, ribozyme, CRISPR, ASO, …).  Structural motifs that can
    occur across several types (e.g. G-quadruplex, pseudoknot, kissing loop) are
    deliberately NOT used as labels.

Usage:
    # Enumerate & classify every RNA structure in the PDB (default):
    python latent_space_analysis/build_pdb_rna_type_mapping.py

    # Restrict to an explicit set of PDB ids:
    python latent_space_analysis/build_pdb_rna_type_mapping.py --pdb_ids 1a9n 6ek0 4v9d

    # Custom output path:
    python latent_space_analysis/build_pdb_rna_type_mapping.py --output some/where.json
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

# ── Storage location ──────────────────────────────────────────────────────────

_HERE = Path(__file__).resolve().parent
DEFAULT_MAPPING_PATH = _HERE / "pdb_rna_types.json"


# ── RNA type taxonomy ─────────────────────────────────────────────────────────
# Homogeneous, RNA-type-only label set.  Colours are used by the interactive
# HTML to draw the "RNA Type" badge.

RNA_TYPE_PALETTE: dict[str, str] = {
    "rRNA":       "#e6194b",
    "tRNA":       "#3cb44b",
    "mRNA":       "#4363d8",
    "tmRNA":      "#911eb4",
    "snRNA":      "#f58231",
    "snoRNA":     "#ffe119",
    "SRP RNA":    "#46f0f0",
    "riboswitch": "#f032e6",
    "ribozyme":   "#bcf60c",
    "CRISPR":     "#fabebe",
    "miRNA":      "#008080",
    "siRNA":      "#00a0a0",
    "lncRNA":     "#e6beff",
    "ASO":        "#9a6324",
    "aptamer":    "#800000",
    "cisreg":     "#808000",
    "viral RNA":  "#000075",
    "other":      "#a0a0a0",
    "unknown":    "#cccccc",
}

# Priority-ordered keyword patterns; the FIRST matching label wins.
# Order encodes specificity (most specific / least ambiguous first).
_RNA_TYPE_PATTERNS: list[tuple[str, list[str]]] = [
    ("CRISPR",     ["crispr", "crrna", "tracrrna", "sgrna", "single guide",
                    "single-guide", "guide rna", "cas9", "cas12", "cas13"]),
    ("snoRNA",     ["small nucleolar", "snorna", "box c/d", "box h/aca",
                    "c/d box", "h/aca box"]),
    ("snRNA",      ["small nuclear rna", "snrna", "spliceosom", "u1 snrna",
                    "u2 snrna", "u4 snrna", "u5 snrna", "u6 snrna", "u12 snrna"]),
    ("SRP RNA",    ["signal recognition particle", "srp rna", "7sl rna", "7sl"]),
    ("tmRNA",      ["tmrna", "transfer-messenger", "transfer messenger", "ssra"]),
    ("riboswitch", ["riboswitch"]),
    ("ribozyme",   ["ribozyme", "hammerhead", "hdv ribozyme",
                    "hepatitis delta virus ribozyme", "group i intron",
                    "group ii intron", "self-splicing", "self splicing",
                    "self-cleaving", "rnase p", "ribonuclease p", "twister",
                    "pistol", "hatchet", "glms", "hairpin ribozyme", "varkud"]),
    ("rRNA",       ["ribosomal rna", "rrna", "ribosome", "ribosomal subunit",
                    "16s", "18s", "23s", "25s", "28s", "5s ribosomal", "5.8s"]),
    ("tRNA",       ["transfer rna", "trna", "aminoacyl", "anticodon"]),
    ("mRNA",       ["messenger rna", "mrna"]),
    ("miRNA",      ["microrna", "mirna", "pre-mirna", "pri-mirna", "let-7"]),
    ("siRNA",      ["small interfering", "sirna", "shrna", "short hairpin rna"]),
    ("lncRNA",     ["long non-coding", "long noncoding", "lncrna", "xist",
                    "hotair", "malat1", "neat1"]),
    ("ASO",        ["antisense oligonucleotide", "antisense oligo", "gapmer",
                    "antisense strand"]),
    ("aptamer",    ["aptamer", "spinach", "broccoli", "mango aptamer",
                    "malachite green"]),
    ("cisreg",     ["internal ribosome entry", "ires", "frameshift",
                    "frameshifting", "rna thermometer", "5' utr", "5'-utr",
                    "3' utr", "3'-utr", "leader rna", "attenuat",
                    "packaging signal"]),
    ("viral RNA",  ["viral rna", "genomic rna", "hiv-1", "sars", "coronavirus",
                    "influenza", "rna virus", "tar rna", "rev response element",
                    "riboswitch-free viral"]),
]


def classify_rna_type(
    title: str,
    pdbx_keywords: str,
    rna_descriptions: list[str],
) -> str:
    """
    Classify an RNA structure into a single RNA-type label.

    Searches the combined lower-cased text of the PDB title, pdbx_keywords, and
    every RNA polymer-entity description against the priority-ordered pattern
    table.  Returns the first matching label, or ``"other"`` when the entry has
    RNA but matches no pattern.
    """
    combined = " ".join([title, pdbx_keywords] + rna_descriptions).lower()
    for label, keywords in _RNA_TYPE_PATTERNS:
        if any(kw in combined for kw in keywords):
            return label
    return "other"


# ── RCSB enumeration + metadata fetch ─────────────────────────────────────────

_RCSB_SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
_RCSB_GRAPHQL_URL = "https://data.rcsb.org/graphql"

_RCSB_GRAPHQL_QUERY = """\
{
  entries(entry_ids: [__IDS__]) {
    rcsb_id
    struct { title }
    struct_keywords { pdbx_keywords }
    polymer_entities {
      entity_poly { rcsb_entity_polymer_type }
      rcsb_polymer_entity { pdbx_description }
    }
  }
}"""


def _post_json(url: str, payload: dict, timeout: int) -> dict:
    """POST a JSON payload and return the decoded JSON response."""
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def fetch_all_rna_entry_ids(page_rows: int = 10000, timeout: int = 60) -> list[str]:
    """
    Enumerate every PDB entry that contains at least one RNA polymer entity,
    via the RCSB Search API.  Returns a sorted list of upper-case PDB ids.
    """
    ids: list[str] = []
    start = 0
    while True:
        query = {
            "query": {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "entity_poly.rcsb_entity_polymer_type",
                    "operator": "exact_match",
                    "value": "RNA",
                },
            },
            "return_type": "entry",
            "request_options": {
                "paginate": {"start": start, "rows": page_rows},
                "results_content_type": ["experimental"],
            },
        }
        try:
            result = _post_json(_RCSB_SEARCH_URL, query, timeout)
        except Exception as exc:
            print(f"[PDB] WARN: search page start={start} failed: {exc}")
            break

        result_set = result.get("result_set") or []
        if not result_set:
            break
        ids.extend(r["identifier"] for r in result_set)
        total = (result.get("total_count") or 0)
        start += page_rows
        if start >= total or len(result_set) < page_rows:
            break

    ids = sorted({i.upper() for i in ids})
    print(f"[PDB] Search API: {len(ids)} RNA-containing entries found.")
    return ids


def fetch_metadata(
    pdb_ids: list[str],
    batch_size: int = 200,
    timeout: int = 60,
) -> dict[str, dict[str, str]]:
    """
    Batch-fetch title + RNA-type for the given PDB ids from RCSB GraphQL.

    Returns a dict keyed by lower-case PDB id:
        {pid: {"title": <str>, "rna_type": <str>}}
    Entries that fail to fetch are simply absent from the result.
    """
    ids_upper = sorted({p.upper() for p in pdb_ids})
    mapping: dict[str, dict[str, str]] = {}

    n_batches = (len(ids_upper) + batch_size - 1) // batch_size
    for bi, start in enumerate(range(0, len(ids_upper), batch_size), start=1):
        batch = ids_upper[start: start + batch_size]
        ids_str = ", ".join(f'"{i}"' for i in batch)
        query = _RCSB_GRAPHQL_QUERY.replace("__IDS__", ids_str)
        try:
            result = _post_json(_RCSB_GRAPHQL_URL, {"query": query}, timeout)
        except Exception as exc:
            print(f"[PDB] WARN: GraphQL batch {bi}/{n_batches} failed: {exc}")
            continue

        for entry in (result.get("data") or {}).get("entries") or []:
            pid = (entry.get("rcsb_id") or "").lower()
            if not pid:
                continue
            title = ((entry.get("struct") or {}).get("title") or "").strip()
            pdbx_kw = ((entry.get("struct_keywords") or {})
                       .get("pdbx_keywords") or "").strip()
            rna_desc: list[str] = []
            for ent in (entry.get("polymer_entities") or []):
                ptype = ((ent.get("entity_poly") or {})
                         .get("rcsb_entity_polymer_type") or "")
                if ptype == "RNA":
                    desc = ((ent.get("rcsb_polymer_entity") or {})
                            .get("pdbx_description") or "").strip()
                    if desc and desc not in rna_desc:
                        rna_desc.append(desc)
            mapping[pid] = {
                "title": title,
                "rna_type": classify_rna_type(title, pdbx_kw, rna_desc),
            }
        print(f"[PDB] GraphQL batch {bi}/{n_batches} done "
              f"({len(mapping)} entries so far).")

    return mapping


def build_mapping(
    pdb_ids: list[str] | None = None,
    batch_size: int = 200,
) -> dict[str, dict[str, str]]:
    """
    Build the full PDB → (title, rna_type) mapping.

    If *pdb_ids* is None, every RNA-containing entry in the PDB is enumerated
    via the Search API; otherwise only the given ids are fetched.
    """
    if pdb_ids is None:
        pdb_ids = fetch_all_rna_entry_ids()
    mapping = fetch_metadata(pdb_ids, batch_size=batch_size)

    n_classified = sum(1 for v in mapping.values() if v["rna_type"] != "other")
    print(f"[PDB] Mapping built: {len(mapping)} entries, "
          f"{n_classified} with a specific RNA type.")
    return mapping


# ── Load / save ───────────────────────────────────────────────────────────────

def save_mapping(mapping: dict[str, dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Sorted keys + compact separators → small, diff-friendly file.
    path.write_text(
        json.dumps(mapping, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    print(f"[PDB] Mapping → {path}  ({path.stat().st_size / 1024:.0f} KB)")


def load_rna_type_mapping(
    path: Path | None = None,
) -> dict[str, dict[str, str]]:
    """
    Load the precomputed mapping keyed by lower-case PDB id.

    Returns an empty dict (with a warning) if the file is missing, so callers
    degrade gracefully to "unknown" RNA types rather than crashing.
    """
    path = Path(path) if path is not None else DEFAULT_MAPPING_PATH
    if not path.exists():
        print(f"[PDB] WARN: RNA-type mapping not found at {path} — "
              "run build_pdb_rna_type_mapping.py to create it. "
              "RNA types will show as 'unknown'.")
        return {}
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build the precomputed PDB → (title, RNA type) mapping used "
                    "by the interactive latent-space visualisations."
    )
    p.add_argument("--output", type=Path, default=DEFAULT_MAPPING_PATH,
                   help=f"Output JSON path (default: {DEFAULT_MAPPING_PATH}).")
    p.add_argument("--pdb_ids", type=str, nargs="*", default=None,
                   help="Optional explicit list of PDB ids to classify. "
                        "If omitted, every RNA-containing entry in the PDB is used.")
    p.add_argument("--batch_size", type=int, default=200,
                   help="GraphQL batch size (default: 200).")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    mapping = build_mapping(pdb_ids=args.pdb_ids, batch_size=args.batch_size)
    if not mapping:
        sys.exit("[PDB] ERROR: empty mapping — nothing written.")
    save_mapping(mapping, args.output)


if __name__ == "__main__":
    main()
