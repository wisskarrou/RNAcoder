"""
Interactive UMAP visualization of RNA embeddings as a standalone HTML page.

A dropdown lets you switch coloring criteria without recomputing the UMAP:
  • base_pairs mode: LW Family / Nucleotide Pair
  • backbone mode:   Nucleotide Pair / Secondary Structure
  • residues mode:   Residue Type / Secondary Structure

Hovering over a point shows the PyMOL-rendered structure from
renders/<sample_name>.png (placed next to the output HTML).
CIFs are rendered automatically if --cif_dir is supplied and PyMOL is available.

Usage:
    python latent_space_analysis/visualize_latent_space_interactive.py \\
        --embeddings_dir embeddings/my_run \\
        --sampling_index data/base_pairs_dataset_nr_5A/sampling_index.json \\
        --mode base_pairs \\
        --cif_dir cif_reconstructions/ \\
        --output dashboard/my_run/umap_interactive.html

Output:
    <output>                             HTML page
    <output_parent>/renders/<name>.png   one PNG per visible point (PyMOL renders)
"""

import argparse
import json
import shutil
import subprocess
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

# ── Reuse helpers from visualize_latent_space.py ─────────────────────────────
_here = Path(__file__).resolve().parent
sys.path.insert(0, str(_here))
from visualize_latent_space import (  # noqa: E402
    load_embeddings,
    load_labels_by,
    assign_colors,
    run_umap_balanced,
    subsample_for_plot,
    water_filling_caps,
    make_palette,
    filter_top_n_labels,
    _NT_PAIR_TOP_N,
    LW_FAMILIES,
    LW_PALETTE,
    NT_PAIR_PALETTE,
    NT_TYPE_PALETTE,
    SEC_ELEM_PALETTE,
    COLOR_BY_PER_MODE,
    COLOR_BY_LABELS,
)

from RNAcoder.constants.atom_types import MODIFIED_RESIDUE_NAMES



# ── PyMOL rendering ───────────────────────────────────────────────────────────

def _rna_id(sample_name: str) -> str:
    """Extract the PDB/RNA ID prefix from a sample name like '1a9n.Q.0_1a9n.Q.22'."""
    return sample_name.split(".")[0]


def _render_cif_to_png(cif_path: Path, png_path: Path) -> bool:
    """Render a CIF to PNG using PyMOL in headless mode. Returns True on success."""
    if shutil.which("pymol") is None:
        print(f"[PyMOL] unavailable — cannot render {cif_path.name}")
        return False
    script = (
        "color red, chain A+B; color green, chain C+D; "
        "show sticks; hide lines; bg_color white; zoom all; "
        f"ray 800,600; png {png_path.resolve()}, dpi=100; quit"
    )
    try:
        result = subprocess.run(
            ["pymol", "-c", str(cif_path.resolve()), "-d", script],
            capture_output=True, text=True, timeout=120,
        )
    except subprocess.TimeoutExpired:
        print(f"[PyMOL] TIMEOUT rendering {cif_path.name} (>120s)")
        return False

    if result.returncode != 0 or not png_path.exists():
        print(
            f"[PyMOL] FAILED rendering {cif_path.name} "
            f"(returncode={result.returncode}, png_written={png_path.exists()})\n"
            f"--- stderr ---\n{result.stderr}\n"
            f"--- stdout ---\n{result.stdout}"
        )
        return False
    return True


def _placeholder_png(png_path: Path, label: str) -> None:
    """Write a grey placeholder PNG (used when PyMOL renders fail)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.set_facecolor("#dddddd")
    ax.text(0.5, 0.5, f"no render\n{label[:24]}", ha="center", va="center",
            fontsize=8, transform=ax.transAxes)
    ax.axis("off")
    fig.savefig(png_path, dpi=72, bbox_inches="tight")
    plt.close(fig)


def prepare_renders(
    names: list[str],
    cif_dir: Path,
    renders_dir: Path,
    max_renders: int,
    num_workers: int = 4,
) -> set[str]:
    """
    For each sample name look for a pre-existing PNG or render from its CIF.
    Missing PNGs (up to *max_renders* of them) are rendered in parallel with a
    thread pool — each PyMOL invocation is a separate blocking subprocess, so
    threads overlap the wait time instead of rendering one-by-one.
    Returns the set of names that ended up with a PNG in renders_dir.
    """
    renders_dir.mkdir(parents=True, exist_ok=True)
    available: set[str] = set()
    to_render: list[tuple[str, Path, Path]] = []

    for name in names:
        png_path = renders_dir / f"{name}.png"
        if png_path.exists():
            available.add(name)
            continue
        if len(to_render) >= max_renders:
            continue
        cif_path = cif_dir / _rna_id(name) / f"{name}.cif"
        if not cif_path.exists():
            continue
        to_render.append((name, cif_path, png_path))

    _placeholder_lock = threading.Lock()

    def _render_one(job: tuple[str, Path, Path]) -> str:
        name, cif_path, png_path = job
        if not _render_cif_to_png(cif_path, png_path):
            # PyMOL unavailable or failed — write placeholder so the panel has
            # something to show rather than a broken image icon. matplotlib's
            # pyplot state is not thread-safe, so serialize this fallback.
            with _placeholder_lock:
                _placeholder_png(png_path, name)
        return name

    if to_render:
        with ThreadPoolExecutor(max_workers=max(1, num_workers)) as executor:
            for name in tqdm(
                executor.map(_render_one, to_render),
                total=len(to_render),
                desc="PyMOL renders",
            ):
                available.add(name)

    if names:
        print(f"[Interactive] {len(available)}/{len(names)} visible points have PNG renders.")
    return available


# ── Palette registry ──────────────────────────────────────────────────────────

_BASE_PALETTES: dict[str, dict[str, str]] = {
    "lw":                LW_PALETTE,
    "nt_pair":           NT_PAIR_PALETTE,
    "nt_type":           NT_TYPE_PALETTE,
    "secondary_element": SEC_ELEM_PALETTE,
}

# Canonical display order per criterion (None → sort alphabetically)
_LABEL_ORDER: dict[str, list[str] | None] = {
    "lw":                LW_FAMILIES,
    "nt_pair":           None,
    "nt_type":           ["A", "G", "U", "C"],
    "secondary_element": ["stem", "hairpin", "internal", "loop",
                          "multiloop", "junction", "external", "pseudoknot"],
}


# ── Plotly data builder ───────────────────────────────────────────────────────

def _build_criterion_traces(
    embedding_2d: np.ndarray,
    names: list[str],
    label_map: dict[str, str],       # name → label for this criterion
    palette: dict[str, str],
    available_renders: set[str],
    label_order: list[str] | None,
) -> list[dict]:
    """Build one Plotly scatter trace per unique label for a single criterion."""
    label_arr = np.array([label_map.get(n, "unknown") for n in names])
    name_arr  = np.array(names)

    freq: dict[str, int] = defaultdict(int)
    for lbl in label_arr:
        freq[lbl] += 1

    # Determine drawing order
    if label_order is not None:
        ordered = [l for l in label_order if l in freq]
        ordered += [l for l in sorted(freq) if l not in set(label_order) and l != "unknown"]
    else:
        ordered = sorted(l for l in freq if l != "unknown")
    if "unknown" in freq:
        ordered.append("unknown")

    traces: list[dict] = []
    for lbl in ordered:
        if freq.get(lbl, 0) == 0:
            continue
        mask = label_arr == lbl
        # customdata: [name, has_render] — criterion label lives in the trace name
        customdata = [
            [n, (n in available_renders)]
            for n in name_arr[mask].tolist()
        ]
        traces.append({
            "type": "scatter",
            "mode": "markers",
            "name": f"{lbl}  (n={freq[lbl]})",
            "x": embedding_2d[mask, 0].tolist(),
            "y": embedding_2d[mask, 1].tolist(),
            "customdata": customdata,
            "hovertemplate": "%{customdata[0]}<extra></extra>",
            "marker": {
                "color": palette.get(lbl, "#cccccc"),
                "size": 5,
                "opacity": 0.70 if lbl != "unknown" else 0.30,
                "line": {"width": 0},
            },
        })
    return traces


def _build_layout(encoder_name: str, criterion_label: str) -> dict:
    return {
        "title": {
            "text": f"UMAP — {encoder_name}  |  {criterion_label}",
            "font": {"color": "#dddddd", "size": 13},
        },
        "paper_bgcolor": "#111111",
        "plot_bgcolor":  "#111111",
        "xaxis": {
            "title": {"text": "UMAP 1", "font": {"color": "#555555"}},
            "showgrid": False, "zeroline": False, "showticklabels": False,
            "color": "#555555",
        },
        "yaxis": {
            "title": {"text": "UMAP 2", "font": {"color": "#555555"}},
            "showgrid": False, "zeroline": False, "showticklabels": False,
            "color": "#555555",
        },
        "legend": {
            "font": {"color": "#cccccc", "size": 10},
            "bgcolor": "#1c1c1c",
            "bordercolor": "#333333",
            "borderwidth": 1,
            "title": {
                "text": criterion_label,
                "font": {"color": "#888888", "size": 10},
            },
        },
        "margin": {"l": 40, "r": 10, "t": 46, "b": 30},
        "hovermode": "closest",
        "dragmode": "pan",
    }


# ── Modified residue legend builder ──────────────────────────────────────────

_MOD_GROUPS: list[tuple[str, list[str]]] = [
    ("A", ["1MA", "2MA", "A2M", "MA6", "6MZ"]),
    ("G", ["1MG", "2MG", "7MG", "G7M", "OMG", "I"]),
    ("U", ["H2U", "PSU", "2MU", "4SU", "5MU", "OMU"]),
    ("C", ["5MC", "OMC"]),
]


def _build_modified_legend_html(mod_names: dict[str, str]) -> str:
    """Return an HTML table of modified residue code → biological name, grouped by parent base."""
    if not mod_names:
        return ""
    rows: list[str] = []
    known: set[str] = set()
    for parent, codes in _MOD_GROUPS:
        present = [c for c in codes if c in mod_names]
        if not present:
            continue
        rows.append(
            f'<tr><td colspan="2" class="mod-group">{parent}-family</td></tr>'
        )
        for code in present:
            rows.append(
                f'<tr><td class="mod-code">{code}</td>'
                f'<td class="mod-name">{mod_names[code]}</td></tr>'
            )
            known.add(code)
    # Any remaining codes not in the predefined groups
    others = [(c, n) for c, n in sorted(mod_names.items()) if c not in known]
    if others:
        rows.append('<tr><td colspan="2" class="mod-group">other</td></tr>')
        for code, name in others:
            rows.append(
                f'<tr><td class="mod-code">{code}</td>'
                f'<td class="mod-name">{name}</td></tr>'
            )
    return f'<table class="mod-legend-table">{"".join(rows)}</table>'


# ── HTML generation ───────────────────────────────────────────────────────────

# Template placeholders (no curly-brace conflicts with JS):
#   __ENCODER_NAME__         string
#   __ALL_CRITERIA__         JSON: {criterion_key: {label, traces}}
#   __LABELS_BY_NAME__       JSON: {name: {criterion_key: label_string, "nt_identity": ..., "lw": ...}}
#   __PALETTE_BY_CRIT__      JSON: {criterion_key: {label: hex_color}}
#   __INITIAL_CRIT__         string key for the first criterion
#   __DROPDOWN_OPTIONS__     HTML <option> elements
#   __NT_IDENTITY_LABEL__    "Nucleotide Pair" | "Residue Type"
#   __LW_BLOCK_STYLE__       "" (visible) | "display:none"
#   __MODIFIED_LEGEND_HTML__ HTML table of modified residue codes

_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>RNA Latent Space — __ENCODER_NAME__</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #0d0d0d; color: #eeeeee;
    font-family: 'Segoe UI', Arial, sans-serif;
    display: flex; flex-direction: column; height: 100vh; overflow: hidden;
  }
  #header {
    display: flex; align-items: center; gap: 12px;
    padding: 6px 14px;
    background: #1a1a1a; border-bottom: 1px solid #2a2a2a;
    flex-shrink: 0;
  }
  #header-title { font-size: 0.78em; color: #888; flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  #header label { font-size: 0.72em; color: #666; white-space: nowrap; }
  #color-select {
    background: #252525; color: #ddd; border: 1px solid #3a3a3a;
    border-radius: 3px; padding: 3px 6px; font-size: 0.78em; cursor: pointer;
  }
  #color-select:focus { outline: none; border-color: #555; }
  #main { display: flex; flex: 1; overflow: hidden; min-height: 0; }
  #plot-panel { flex: 7; min-width: 0; }
  #info-panel {
    flex: 3; min-width: 220px; max-width: 360px;
    display: flex; flex-direction: column;
    border-left: 1px solid #2a2a2a; background: #111; overflow-y: auto;
  }
  #info-placeholder {
    display: flex; align-items: center; justify-content: center;
    flex: 1; color: #444; font-size: 0.85em; text-align: center;
    padding: 24px; line-height: 1.6;
  }
  #info-content {
    display: none; flex-direction: column; align-items: center;
    padding: 14px 14px 20px; gap: 12px;
  }
  #structure-img {
    width: 100%; border-radius: 4px;
    border: 1px solid #2a2a2a; background: #fff;
  }
  .info-block { width: 100%; }
  .info-label { font-size: 0.6em; color: #555; text-transform: uppercase; letter-spacing: 0.07em; margin-bottom: 3px; }
  .info-value { font-size: 0.78em; color: #ccc; word-break: break-word; }
  #pdb-title-value { font-size: 0.72em; color: #999; line-height: 1.45; font-style: italic; word-break: break-word; }
  #pdb-link { display: inline-block; margin-top: 5px; font-size: 0.72em; color: #6ab7ff; text-decoration: none; }
  #pdb-link:hover { text-decoration: underline; }
  .info-badge {
    display: inline-block; padding: 3px 10px; border-radius: 3px;
    font-size: 0.8em; font-weight: bold; letter-spacing: 0.03em;
    word-break: break-word;
  }
  #criterion-badge { display: inline-block; padding: 3px 10px; border-radius: 3px; font-size: 0.8em; font-weight: bold; letter-spacing: 0.03em; }
  #pin-notice { font-size: 0.65em; color: #444; font-style: italic; text-align: center; margin-top: -4px; }
  #no-img-notice { font-size: 0.7em; color: #555; font-style: italic; text-align: center; }
  #mod-legend { width: 100%; border-top: 1px solid #222; padding-top: 8px; }
  #mod-legend summary {
    cursor: pointer; list-style: none;
    font-size: 0.6em; color: #555; text-transform: uppercase; letter-spacing: 0.07em;
    margin-bottom: 4px; user-select: none;
  }
  #mod-legend summary::-webkit-details-marker { display: none; }
  #mod-legend summary::before { content: "▶  "; font-size: 0.8em; }
  details[open] > summary::before { content: "▼  "; }
  .mod-legend-table { width: 100%; border-collapse: collapse; margin-top: 4px; }
  .mod-group {
    font-size: 0.55em; color: #444; text-transform: uppercase;
    letter-spacing: 0.08em; padding: 5px 0 2px; border-bottom: 1px solid #222;
  }
  .mod-code { font-family: monospace; font-size: 0.75em; color: #999; padding: 2px 8px 2px 2px; white-space: nowrap; vertical-align: top; }
  .mod-name { font-size: 0.7em; color: #666; padding: 2px 0; vertical-align: top; }
</style>
</head>
<body>
<div id="header">
  <span id="header-title">RNA latent space &middot; UMAP &middot; __ENCODER_NAME__</span>
  <label for="color-select">Color by:</label>
  <select id="color-select">__DROPDOWN_OPTIONS__</select>
</div>
<div id="main">
  <div id="plot-panel"></div>
  <div id="info-panel">
    <div id="info-placeholder">Hover or click a point<br>to view its 3D structure</div>
    <div id="info-content">
      <img id="structure-img" src="" alt="">
      <div id="no-img-notice" style="display:none">No render available</div>
      <div class="info-block">
        <div class="info-label">Sample</div>
        <div class="info-value" id="info-name">&mdash;</div>
      </div>
      <div class="info-block">
        <div class="info-label">PDB Structure</div>
        <div id="pdb-title-value">&mdash;</div>
        <a id="pdb-link" href="#" target="_blank" rel="noopener">View in PDB &#8599;</a>
      </div>
      <div class="info-block">
        <div class="info-label">RNA Type</div>
        <span class="info-badge" id="rna-type-badge">&mdash;</span>
      </div>
      <div class="info-block">
        <div class="info-label">__NT_IDENTITY_LABEL__</div>
        <span class="info-badge" id="nt-identity-badge">&mdash;</span>
      </div>
      <div class="info-block" style="__LW_BLOCK_STYLE__">
        <div class="info-label">LW Family</div>
        <span class="info-badge" id="lw-badge">&mdash;</span>
      </div>
      <div class="info-block">
        <div class="info-label" id="criterion-label-text">Coloring criterion</div>
        <span id="criterion-badge">&mdash;</span>
      </div>
      <div id="pin-notice">Click to pin &middot; click again to unpin</div>
      <div id="mod-legend">
        <details>
          <summary>Modified residue codes</summary>
          __MODIFIED_LEGEND_HTML__
        </details>
      </div>
    </div>
  </div>
</div>
<script>
var ALL_CRITERIA     = __ALL_CRITERIA__;
var LABELS_BY_NAME   = __LABELS_BY_NAME__;
var PALETTE_BY_CRIT  = __PALETTE_BY_CRIT__;
var currentCriterion = "__INITIAL_CRIT__";
var pinnedName       = null;

var plotDiv = document.getElementById("plot-panel");
var layout  = ALL_CRITERIA[currentCriterion].layout;
Plotly.newPlot(plotDiv, ALL_CRITERIA[currentCriterion].traces, layout,
               {responsive: true, scrollZoom: true});

// ── Criterion switch ──────────────────────────────────────────────────────────
document.getElementById("color-select").addEventListener("change", function(e) {
  currentCriterion = e.target.value;
  var crit = ALL_CRITERIA[currentCriterion];
  Plotly.react(plotDiv, crit.traces, crit.layout);
  document.getElementById("criterion-label-text").textContent = crit.label;
  // Update pinned point badge if one is selected
  if (pinnedName !== null) {
    _updateBadge(pinnedName);
  }
});

// ── Info panel ────────────────────────────────────────────────────────────────
function _updateBadge(name) {
  var labelMap  = LABELS_BY_NAME[name] || {};
  var label     = labelMap[currentCriterion] || "unknown";
  var palette   = PALETTE_BY_CRIT[currentCriterion] || {};
  var badge     = document.getElementById("criterion-badge");
  badge.textContent        = label;
  badge.style.backgroundColor = palette[label] || "#555555";
  badge.style.color           = "#ffffff";
  document.getElementById("criterion-label-text").textContent =
    ALL_CRITERIA[currentCriterion].label;
}

function _updateFixedBadges(name) {
  var labelMap = LABELS_BY_NAME[name] || {};

  // PDB structure title (plain text) + external link to the RCSB entry.
  var title = labelMap["pdb_title"] || "";
  document.getElementById("pdb-title-value").textContent = title || "—";
  var pid = (name.split(".")[0] || "").toUpperCase();
  var pdbLink = document.getElementById("pdb-link");
  pdbLink.href        = "https://www.rcsb.org/structure/" + pid;
  pdbLink.textContent = "View " + pid + " in PDB ↗";

  // RNA type badge
  var rnaType      = labelMap["rna_type"] || "unknown";
  var rnaTypePal   = PALETTE_BY_CRIT["rna_type"] || {};
  var rnaTypeBadge = document.getElementById("rna-type-badge");
  rnaTypeBadge.textContent           = rnaType;
  rnaTypeBadge.style.backgroundColor = rnaTypePal[rnaType] || "#555555";
  rnaTypeBadge.style.color           = "#ffffff";

  var ntLabel = labelMap["nt_identity"] || "unknown";
  var ntPal   = PALETTE_BY_CRIT["nt_identity"] || {};
  var ntBadge = document.getElementById("nt-identity-badge");
  ntBadge.textContent           = ntLabel;
  ntBadge.style.backgroundColor = ntPal[ntLabel] || "#555555";
  ntBadge.style.color           = "#ffffff";

  var lwLabel = labelMap["lw"] || "unknown";
  var lwPal   = PALETTE_BY_CRIT["lw"] || {};
  var lwBadge = document.getElementById("lw-badge");
  lwBadge.textContent           = lwLabel;
  lwBadge.style.backgroundColor = lwPal[lwLabel] || "#444444";
  lwBadge.style.color           = "#ffffff";
}

function showPoint(name, hasRender) {
  document.getElementById("info-placeholder").style.display = "none";
  document.getElementById("info-content").style.display = "flex";

  var img   = document.getElementById("structure-img");
  var noImg = document.getElementById("no-img-notice");
  if (hasRender) {
    img.src = "renders/" + encodeURIComponent(name) + ".png";
    img.style.display = "";
    noImg.style.display = "none";
    img.onerror = function() { img.style.display = "none"; noImg.style.display = ""; };
  } else {
    img.style.display = "none";
    noImg.style.display = "";
  }
  document.getElementById("info-name").textContent = name;
  _updateFixedBadges(name);
  _updateBadge(name);
}

plotDiv.on("plotly_hover", function(data) {
  if (pinnedName !== null) return;
  var pt = data.points[0];
  showPoint(pt.customdata[0], pt.customdata[1]);
});

plotDiv.on("plotly_unhover", function() {
  if (pinnedName !== null) return;
  document.getElementById("info-placeholder").style.display = "flex";
  document.getElementById("info-content").style.display = "none";
});

plotDiv.on("plotly_click", function(data) {
  var pt   = data.points[0];
  var name = pt.customdata[0];
  if (pinnedName === name) {
    pinnedName = null;
    document.getElementById("pin-notice").textContent =
      "Click to pin · click again to unpin";
  } else {
    pinnedName = name;
    document.getElementById("pin-notice").textContent =
      "📌 Pinned — click same point to unpin";
    showPoint(pt.customdata[0], pt.customdata[1]);
  }
});
</script>
</body>
</html>
"""


def generate_html(
    criteria: dict[str, dict],          # {key: {label, traces, layout}}
    labels_by_name: dict[str, dict],    # {name: {criterion_key: label_str, "nt_identity": ..., "lw": ...}}
    palette_by_crit: dict[str, dict],   # {criterion_key: {label: hex}}
    encoder_name: str,
    output_path: Path,
    *,
    mode: str = "base_pairs",
    modified_residue_names: dict[str, str] | None = None,
) -> None:
    initial_crit = next(iter(criteria))

    nt_identity_label = "Residue Type" if mode == "residues" else "Nucleotide Pair"
    lw_block_style    = "" if mode == "base_pairs" else "display:none"
    mod_legend_html   = _build_modified_legend_html(modified_residue_names or {})

    dropdown_options = "".join(
        f'<option value="{k}"{"" if k != initial_crit else " selected"}>{v["label"]}</option>'
        for k, v in criteria.items()
    )
    all_criteria_json    = json.dumps(criteria,       separators=(",", ":"))
    labels_by_name_json  = json.dumps(labels_by_name, separators=(",", ":"))
    palette_by_crit_json = json.dumps(palette_by_crit, separators=(",", ":"))

    html = _HTML_TEMPLATE \
        .replace("__ENCODER_NAME__",       encoder_name) \
        .replace("__ALL_CRITERIA__",       all_criteria_json) \
        .replace("__LABELS_BY_NAME__",     labels_by_name_json) \
        .replace("__PALETTE_BY_CRIT__",    palette_by_crit_json) \
        .replace("__INITIAL_CRIT__",       initial_crit) \
        .replace("__DROPDOWN_OPTIONS__",   dropdown_options) \
        .replace("__NT_IDENTITY_LABEL__",  nt_identity_label) \
        .replace("__LW_BLOCK_STYLE__",     lw_block_style) \
        .replace("__MODIFIED_LEGEND_HTML__", mod_legend_html)

    output_path.write_text(html, encoding="utf-8")
    print(f"[Interactive] HTML → {output_path}")


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_interactive(
    embeddings_dir: Path,
    sampling_index_path: Path,
    output_path: Path,
    encoder_name: str,
    mode: str = "base_pairs",
    cif_dir: Path | None = None,
    n_neighbors: int = 100,
    min_dist: float = 0.05,
    seed: int = 42,
    balance_cap: int = 500,
    plot_cap: int = 300,
    max_renders: int = 20_000,
    num_workers: int = 4,
    umap_names: list[str] | None = None,
    rna_type_map: dict[str, dict] | None = None,
    rna_type_palette: dict[str, str] | None = None,
) -> None:
    """
    Full pipeline: load embeddings → fit UMAP once → build one trace-set per
    applicable criterion → render PNGs → write multi-criterion HTML.

    umap_names: if provided, use this fixed list of sample names for the
    display subsample instead of random stratified sampling.  Every name
    must be present in the embeddings directory; unknown names are silently
    skipped.  CIFs/PNGs are only expected for this pre-computed set.

    rna_type_map: optional precomputed {pdb_id: {"title", "rna_type"}} mapping
    (see latent_space_analysis/build_pdb_rna_type_mapping.py).  When provided,
    an "RNA Type" coloring option is added to the dropdown and the info panel
    shows the PDB structure title + an RNA-type badge.  rna_type_palette maps
    each RNA-type label to a hex colour.
    """
    color_by_options = COLOR_BY_PER_MODE.get(mode, COLOR_BY_PER_MODE["base_pairs"])

    # Load embeddings
    names, matrix = load_embeddings(embeddings_dir, mode=mode)

    # Load labels for the first criterion (used to fit the balanced UMAP)
    primary_criterion = color_by_options[0]
    primary_labels    = load_labels_by(sampling_index_path, primary_criterion)
    primary_palette   = make_palette(set(primary_labels.values()),
                                     _BASE_PALETTES[primary_criterion])
    primary_families, _, _ = assign_colors(names, primary_labels, primary_palette)

    # ── Re-balance nucleotide-type composition (residues mode only) ────────────
    # Standard bases (A/U/C/G) heavily outnumber modified residues. Whichever
    # criterion is used to balance the fit/display subsampling (often
    # secondary_element, not nt_type), re-stratify by nt_type with a
    # water-filled per-class cap: rare modified families are shown in full,
    # common ones are capped, and standard bases are capped hardest of all —
    # while the total number of points shown stays the same as the plain
    # per-class cap on the primary criterion would have produced.
    selection_key: list[str] | None = None
    selection_caps_fit: dict[str, int] | None = None
    nt_type_counts: dict = {}
    primary_freq: dict = defaultdict(int)
    for f in primary_families:
        primary_freq[f] += 1
    if mode == "residues":
        nt_type_map = load_labels_by(sampling_index_path, "nt_type")
        nt_type_labels = [nt_type_map.get(n, "unknown") for n in names]
        nt_type_counts = defaultdict(int)
        for lbl in nt_type_labels:
            nt_type_counts[lbl] += 1
        selection_key = nt_type_labels

        n_modified_types = sum(1 for k in nt_type_counts if k in MODIFIED_RESIDUE_NAMES)
        if balance_cap > 0:
            fit_budget = sum(min(c, balance_cap) for c in primary_freq.values())
            selection_caps_fit = water_filling_caps(nt_type_counts, fit_budget)
        print(
            f"[Interactive] Residue mode: re-balancing {len(nt_type_counts)} "
            f"nucleotide types ({n_modified_types} modified) via water-filling "
            f"(totals unchanged, redistributed toward modified residues)."
        )

    # Fit UMAP once on the primary criterion's family labels
    if balance_cap > 0:
        embedding_2d = run_umap_balanced(
            matrix, primary_families,
            n_neighbors=n_neighbors, min_dist=min_dist,
            seed=seed, balance_cap=balance_cap,
            selection_key=selection_key, selection_caps=selection_caps_fit,
        )
    else:
        from umap import UMAP
        print("[Interactive] Running UMAP (unbalanced) …")
        reducer = UMAP(n_components=2, n_neighbors=n_neighbors,
                       min_dist=min_dist, random_state=seed, verbose=False)
        embedding_2d = reducer.fit_transform(matrix)

    # Subsample for display.
    # If a fixed list was pre-computed upstream, use it directly; otherwise
    # fall back to stratified random sampling (plot_cap per class).
    if umap_names is not None:
        name_to_idx = {n: i for i, n in enumerate(names)}
        vis_indices  = [name_to_idx[n] for n in umap_names if n in name_to_idx]
        vis_names    = [umap_names[i] for i, n in enumerate(umap_names) if n in name_to_idx]
        vis_embedding = embedding_2d[vis_indices]
        print(f"[Interactive] Using pre-computed UMAP sample list: "
              f"{len(vis_names)} points ({len(umap_names) - len(vis_names)} skipped — "
              "not found in embeddings directory).")
        print(f"vis_names={vis_names}")
        print(f"umap_names={umap_names}")

    elif plot_cap > 0:
        selection_caps_plot = None
        if mode == "residues":
            plot_budget = sum(min(c, plot_cap) for c in primary_freq.values())
            selection_caps_plot = water_filling_caps(nt_type_counts, plot_budget)
        idx_as_2d = np.arange(len(names)).reshape(-1, 1)
        kept_idx_2d, _ = subsample_for_plot(
            idx_as_2d, primary_families, plot_cap, seed,
            selection_key=selection_key, selection_caps=selection_caps_plot,
        )
        keep_arr      = kept_idx_2d[:, 0]
        vis_names     = [names[i] for i in keep_arr]
        vis_embedding = embedding_2d[keep_arr]
    else:
        vis_names     = names
        vis_embedding = embedding_2d

    # Render PNGs for visible points
    renders_dir = output_path.parent / "renders"
    if cif_dir is not None and cif_dir.is_dir():
        available_renders = prepare_renders(
            vis_names, cif_dir, renders_dir, max_renders, num_workers=num_workers,
        )
    else:
        available_renders = {
            n for n in vis_names if (renders_dir / f"{n}.png").exists()
        }

    # Build per-criterion trace sets and collect label data
    criteria: dict[str, dict] = {}
    labels_by_name: dict[str, dict] = {n: {} for n in vis_names}
    palette_by_crit: dict[str, dict] = {}

    for crit_key in color_by_options:
        crit_label  = COLOR_BY_LABELS[crit_key]
        crit_labels = load_labels_by(sampling_index_path, crit_key)
        if crit_key == "nt_pair":
            crit_labels = filter_top_n_labels(crit_labels, top_n=_NT_PAIR_TOP_N)
        crit_palette = make_palette(
            {crit_labels.get(n, "unknown") for n in vis_names},
            _BASE_PALETTES[crit_key],
        )
        # Populate the per-name label map (for the info panel badge)
        for n in vis_names:
            labels_by_name[n][crit_key] = crit_labels.get(n, "unknown")

        traces = _build_criterion_traces(
            vis_embedding, vis_names, crit_labels,
            crit_palette, available_renders,
            label_order=_LABEL_ORDER.get(crit_key),
        )
        criteria[crit_key] = {
            "label":  crit_label,
            "traces": traces,
            "layout": _build_layout(encoder_name, crit_label),
        }
        palette_by_crit[crit_key] = crit_palette

    # ── RNA type: coloring criterion + info-panel badge (precomputed map) ─────
    # rna_type_map is built offline by build_pdb_rna_type_mapping.py, keyed by
    # lowercase PDB id.  No network is touched here.
    if rna_type_map is not None:
        rna_type_palette = rna_type_palette or {}
        rna_type_labels = {
            n: rna_type_map.get(_rna_id(n), {}).get("rna_type", "unknown")
            for n in vis_names
        }
        rna_type_pal = make_palette(
            set(rna_type_labels.values()) | {"unknown"},
            rna_type_palette,
        )
        # Drawing / legend order follows the palette definition order.
        rna_type_order = [l for l in rna_type_palette if l != "unknown"]
        rna_type_traces = _build_criterion_traces(
            vis_embedding, vis_names, rna_type_labels,
            rna_type_pal, available_renders,
            label_order=rna_type_order,
        )
        criteria["rna_type"] = {
            "label":  "RNA Type",
            "traces": rna_type_traces,
            "layout": _build_layout(encoder_name, "RNA Type"),
        }
        palette_by_crit["rna_type"] = rna_type_pal
        for n in vis_names:
            labels_by_name[n]["rna_type"]  = rna_type_labels[n]
            labels_by_name[n]["pdb_title"] = rna_type_map.get(
                _rna_id(n), {}).get("title", "")

    # ── Always-visible info panel fields: nt_identity + lw ───────────────────
    # Load unfiltered labels (no top_n remapping) so the panel shows the true identity.
    nt_identity_key = "nt_type" if mode == "residues" else "nt_pair"
    nt_identity_labels_raw = load_labels_by(sampling_index_path, nt_identity_key)
    nt_identity_pal = make_palette(
        {nt_identity_labels_raw.get(n, "unknown") for n in vis_names},
        _BASE_PALETTES[nt_identity_key],
    )

    # LW labels: always loaded; only displayed in the panel for base_pairs mode.
    lw_labels_raw = load_labels_by(sampling_index_path, "lw")
    lw_pal = make_palette(
        {lw_labels_raw.get(n, "unknown") for n in vis_names},
        LW_PALETTE,
    )

    for n in vis_names:
        labels_by_name[n]["nt_identity"] = nt_identity_labels_raw.get(n, "unknown")
        labels_by_name[n]["lw"]          = lw_labels_raw.get(n, "unknown")

    palette_by_crit["nt_identity"] = nt_identity_pal
    palette_by_crit["lw"]          = lw_pal

    output_path.parent.mkdir(parents=True, exist_ok=True)
    generate_html(
        criteria, labels_by_name, palette_by_crit, encoder_name, output_path,
        mode=mode,
        modified_residue_names=MODIFIED_RESIDUE_NAMES,
    )


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Interactive HTML UMAP of RNA latent space with coloring switcher."
    )
    p.add_argument("--embeddings_dir",  type=Path, required=True)
    p.add_argument("--sampling_index",  type=Path, default=None)
    p.add_argument("--mode",            type=str,  default="base_pairs",
                   choices=list(COLOR_BY_PER_MODE),
                   help="Dataset mode — controls which coloring options appear in the "
                        "dropdown (default: base_pairs).")
    p.add_argument("--cif_dir",         type=Path, default=None,
                   help="Root CIF directory (cif_reconstructions/). "
                        "Used to render PNGs for each visible point.")
    p.add_argument("--output",          type=Path, default=None,
                   help="Output HTML path (default: <embeddings_dir>/umap_interactive.html).")
    p.add_argument("--n_neighbors",     type=int,   default=100)
    p.add_argument("--min_dist",        type=float, default=0.05)
    p.add_argument("--seed",            type=int,   default=42)
    p.add_argument("--balance_cap",     type=int,   default=500)
    p.add_argument("--plot_cap",        type=int,   default=300)
    p.add_argument("--max_renders",     type=int,   default=20_000,
                   help="Maximum number of new PyMOL renders to generate (default: 20000).")
    p.add_argument("--num_workers",     type=int,   default=4,
                   help="Thread-pool size for parallel PyMOL renders (default: 4).")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    embeddings_dir = args.embeddings_dir.resolve()
    if not embeddings_dir.is_dir():
        sys.exit(f"[ERROR] embeddings_dir not found: {embeddings_dir}")

    if args.sampling_index is not None:
        sampling_index_path = args.sampling_index.resolve()
    else:
        script_dir = Path(__file__).resolve().parent
        sampling_index_path = (
            script_dir.parent / "data/base_pairs_dataset_nr_5A/sampling_index.json"
        )
        if not sampling_index_path.exists():
            sampling_index_path = Path(
                "data/base_pairs_dataset_nr_5A/sampling_index.json"
            ).resolve()

    output_path  = args.output or (embeddings_dir / "umap_interactive.html")
    encoder_name = embeddings_dir.name

    # Precomputed PDB → (title, RNA type) mapping (offline; empty if not built).
    from build_pdb_rna_type_mapping import RNA_TYPE_PALETTE, load_rna_type_mapping
    rna_type_map = load_rna_type_mapping() or None

    run_interactive(
        embeddings_dir      = embeddings_dir,
        sampling_index_path = sampling_index_path,
        output_path         = output_path,
        encoder_name        = encoder_name,
        mode                = args.mode,
        cif_dir             = args.cif_dir,
        n_neighbors         = args.n_neighbors,
        min_dist            = args.min_dist,
        seed                = args.seed,
        balance_cap         = args.balance_cap,
        plot_cap            = args.plot_cap,
        max_renders         = args.max_renders,
        num_workers         = args.num_workers,
        rna_type_map        = rna_type_map,
        rna_type_palette    = RNA_TYPE_PALETTE,
    )


if __name__ == "__main__":
    main()
