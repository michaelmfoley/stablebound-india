# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: stablebound-india
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Chhattisgarh district lineage as a network graph
#
# A directed graph (`networkx`) of how Chhattisgarh's districts descend from the
# **seven units present in 1991**: **Bastar, Bilaspur, Rajnandgaon, Durg, Raigarh,
# Raipur, and Surguja**. These are the roots; every later district is reached by
# following *split* events forward in time to 2022.
#
# **Data source:** `_review/chhattisgarh_lineage_events.csv` (derived from
# `stablebound/regression/india/_prepared/lineage.csv`), the same table behind the
# paper's forest figure (`_review/chhattisgarh_lineage_tree.tex`).
#
# **Modelling choices**
# - **Nodes** = administrative units, keyed by their stable ID (`IN.ADM2.xxxxx`). The
#   short label is the last five digits; two units can share a *name* but never an ID.
# - **Edges** = `Split` events, drawn parent → child. A split retires the parent and
#   creates its children.
# - **`Coarse` events** (the 2000 re-parenting of 16 founding districts from Madhya
#   Pradesh into the new state of Chhattisgarh) keep the same ID — they are recorded
#   as the node attribute `joined_cg = 2000`, not drawn as edges.
# - The result is a **directed acyclic graph, not a strict tree**: two children have
#   two parents each (Kawardha; Sarangarh-Bilaigarh). Those second-parent edges are
#   what make the lineage a DAG.

# %%
# --- Imports and paths -----------------------------------------------
#
# Ported from the authors' earlier network-figure notebook. Cell
# content is unchanged except for this header and the events cell below.
# %matplotlib inline
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Find the repo without depending on the working directory. `__file__` exists
# when this file runs as a script; a notebook cell has none, so fall back to the
# cwd and walk up until the marker is found. That makes this work run as
# `python figures/fig03_chhattisgarh_network.py` from the repo root, as a notebook executed in
# place, or from any other directory.
try:
    _START = Path(__file__).resolve().parent
except NameError:                                  # notebook: no __file__
    _START = Path.cwd().resolve()
REPO = next(p for p in (_START, *_START.parents)
                  if (p / "pipeline" / "_paths.py").exists())
sys.path.insert(0, str(REPO / 'pipeline'))
sys.path.insert(0, str(REPO / 'figures'))
from _paths import ensure_proj
ensure_proj()
import _plot_config as pc   # applies the shared figure style on import

PREPARED = REPO / 'out' / '05_model_inputs'
OUT_DIR  = REPO / 'out' / 'figures'
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f'PREPARED = {PREPARED}')
print(f'OUT_DIR  = {OUT_DIR}')

# %% [markdown]
# ## Parameters you may want to change
#
# Style (font, sizes, widths) comes from `figures/_plot_config.py`. This figure
# has its own legend colours (`OKABE`), which are not the paper's line roles.
# The layout knobs (`LEAF_STEP` ... `ROOT_ORDER`) sit with the layout code in
# section 4, and the per-node `NUDGE` tables in the cell after it, because they
# are meant to be edited and re-run in place. Lines meant to be edited by hand
# carry an `# EDIT:` tag.

# %%
# The figure is a full-width, full-height page (17 x 23 cm) in the manuscript.
FIG_WIDTH = pc.W_FULL
FIG_HEIGHT = 23.0 / 2.54                                         # EDIT
LABEL_SIZE = pc.TICK_SIZE          # node label text, pt (the boxes grow with it)   # EDIT
ARROW_WIDTH, ARROW_SIZE = 0.6, 6   # split-edge line width and arrowhead size          # EDIT
OKABE = {"founder": "#1fd1a1",   # green - original districts in Madhya Pradesh (1991)
         "kept":    "#F5A142",   # orange - kept a parent's name (new ID)
         "new":     "#faecc8",   # beige - new-name child
         "edge":    "#7A7A7B",   # split edge
         "state":   "#1fd1a1"}   # green - 2000 statehood marker
LEGEND_LOC = "upper center"        # anchored below the axis (see the draw cell)   # EDIT
# --- Lines: the two guides this figure draws (the network itself is drawn by
#     networkx and is not a Line). show=False hides one; edit the fields to restyle.
LINES = {
    'year_guides': pc.Line(None, color="0.85", lw=0.4, zorder=0.5),                       # faint column per event year
    'statehood':   pc.Line("Statehood (2000)", color=OKABE["state"], lw=pc.LINE_GUIDE, ls=(0, (5, 3)), zorder=0.6),
}
pc.lines_table(LINES)

# %% [markdown]
# ## 1. Load the lineage events

# %%
# --- Chhattisgarh lineage events -------------------------------------
#
# The original read paper/_review/chhattisgarh_lineage_events.csv, a 65-row file
# that nothing in the repository generates -- so the figure was not actually
# reproducible. The same 65 rows derive exactly from the lineage:
#
#   seed  = the seven 1991 founder districts
#   close = their descendants through territorial events (Split/Merge/Redistribute)
#   events = every lineage row touching that closure, Coarse included
#            (Coarse is the 2000 Madhya Pradesh -> Chhattisgarh transfer)
#
# Verified against the original CSV: 65 of 65 rows, none extra, none missing.
FOUNDERS_1991 = ["Bastar", "Bilaspur", "Rajnandgaon", "Durg",
                 "Raigarh", "Raipur", "Surguja"]

_lin = pd.read_csv(PREPARED / 'lineage.csv')
_terr = _lin[_lin.event_type.isin(["Split", "Merge", "Redistribute"])]

# Founder ids: parents bearing a founder name whose child later sits in
# Chhattisgarh. Seeded from the 1998 splits, the first events in the region.
_seed = set(_terr[(_terr.parent_name.isin(FOUNDERS_1991))
                  & (_terr.child_coarse_name.isin(["Chhattisgarh", "Madhya Pradesh"]))].parent_id)
_frontier, _closure = set(_seed), set(_seed)
while _frontier:
    _kids = set(_terr[_terr.parent_id.isin(_frontier)].child_id) - _closure
    _closure |= _kids
    _frontier = _kids

events = _lin[_lin.parent_id.isin(_closure) | _lin.child_id.isin(_closure)].copy()
events = events[["event_year", "event_type", "parent_name", "parent_id",
                 "child_name", "child_id"]].reset_index(drop=True)

print(f"Derived {len(events)} events for {len(_closure)} Chhattisgarh-lineage units")
print(events["event_type"].value_counts().to_string())
events.head()


# %% [markdown]
# ## 2. Build the directed graph
#
# Each `Split` row becomes a `parent → child` edge. We then attach metadata to every
# node and flag, for each multi-parent child, which incoming edge is the "second"
# parent (the one that turns the tree into a DAG).

# %%
short = lambda uid: uid.rsplit(".", 1)[-1]

splits = events[events.event_type == "Split"]
coarse = events[events.event_type == "Coarse"]

# Single-letter names below (G, n, u, v, x, y) are the conventional graph and
# plotting vocabulary and are kept deliberately: `G.nodes[n]` reads better to
# anyone who has used networkx than a spelled-out equivalent would.
G = nx.DiGraph()
for split in splits.itertuples():
    G.add_edge(split.parent_id, split.child_id,
               event_year=int(split.event_year), event_type="Split")

# --- node metadata ---
names, birth = {}, {}
for split in splits.itertuples():
    names[split.parent_id] = split.parent_name
    names[split.child_id] = split.child_name
    # A district can be created by more than one event; the EARLIEST is its
    # birth year, which is the column the layout will place it in. 9999 is the
    # sentinel for "nothing seen yet", so the first real year always wins.
    birth[split.child_id] = min(int(split.event_year),
                                birth.get(split.child_id, 9999))

# In-degree zero means nothing created it within this window, so it was already
# there at the 1991 baseline.
roots = [n for n in G.nodes if G.in_degree(n) == 0]              # the 1991 founders
coarse_year = {row.child_id: int(row.event_year) for row in coarse.itertuples()}
kept = {v for u, v in G.edges if names[v] == names[u]}           # name-preserving children

for n in G.nodes:
    G.nodes[n]["name"] = names[n]
    G.nodes[n]["short_id"] = short(n)
    G.nodes[n]["birth_year"] = 1991 if n in roots else birth[n]
    G.nodes[n]["is_founder"] = n in roots
    G.nodes[n]["kept_name"] = n in kept                          # kept a parent's name, new ID
    G.nodes[n]["n_parents"] = G.in_degree(n)
    if n in coarse_year:
        G.nodes[n]["joined_cg"] = coarse_year[n]                 # re-parented into Chhattisgarh

# --- mark the non-primary parent edge of each multi-parent child ---
primary_parent = {}
for u, v in G.edges:                     # insertion == file order; first parent is primary
    primary_parent.setdefault(v, u)
for u, v in G.edges:
    G.edges[u, v]["secondary"] = primary_parent.get(v) != u

print(f"{G.number_of_nodes()} nodes, {G.number_of_edges()} edges, "
      f"DAG={nx.is_directed_acyclic_graph(G)}")

# %% [markdown]
# ## 3. Verify the structure
#
# Confirm the roots are exactly the seven 1991 founders, count the modern (leaf)
# districts, list the multi-parent nodes, and tally how many present-day districts
# descend from each founder.

# %%
assert nx.is_directed_acyclic_graph(G), "lineage graph must be acyclic"

root_names = sorted(G.nodes[n]["name"] for n in roots)
assert root_names == sorted(FOUNDERS_1991), root_names
print("Roots (1991 founders):", ", ".join(root_names))

leaves = [n for n in G.nodes if G.out_degree(n) == 0]
print(f"Modern districts (leaves): {len(leaves)}")

multi = [n for n in G.nodes if G.in_degree(n) > 1]
print("\nMulti-parent (DAG) nodes:")
for n in multi:
    parents = ", ".join(G.nodes[p]["name"] for p in G.predecessors(n))
    print(f"  {G.nodes[n]['name']} ({G.nodes[n]['short_id']})  <-  {parents}")

# descendants per founder (a founder that co-parents a shared child is credited for it)
rows = []
for root in sorted(roots, key=lambda n: G.nodes[n]["name"]):
    # ALL descendants, not just direct children: the point of the table is how
    # far each 1991 founder's lineage eventually spread.
    descendants = nx.descendants(G, root)
    rows.append({
        "founder": G.nodes[root]["name"],
        "founder_id": G.nodes[root]["short_id"],
        "all_descendants": len(descendants),
        # A descendant with no children of its own is a district that still
        # exists today -- a leaf of this founder's lineage.
        "modern_districts": sum(G.out_degree(d) == 0 for d in descendants),
    })
pd.DataFrame(rows)

# %% [markdown]
# ## 4. Tidy-tree layout on a time axis
#
# The *y* coordinate comes from a post-order sweep (vertical room reserved in
# proportion to each label's height; multi-parent children sit under their
# **primary** parent). The *x* coordinate encodes **time** on a monotone,
# time-warped axis: linear in year at `PER_YEAR` units/yr, with the gap between
# consecutive event columns clipped to `[MIN_COL_GAP, MAX_COL_GAP]` so labels
# never collide and quiet periods don't waste space. `year_to_x` interpolates the
# warp for off-column years (the 2000 statehood marker).
#
# `ROOT_ORDER` fixes the top-to-bottom order of the seven founder blocks so that
# the two parents of each shared child are **adjacent** — Bilaspur next to
# Rajnandgaon (Kawardha) and Raigarh next to Raipur (Sarangarh-Bilaigarh) — which
# keeps the second-parent arrows short. Edit the list to taste.

# %%
# Layout knobs (data units; the canvas size does not change them).        # EDIT
LEAF_STEP = 2.4    # base spacing between adjacent leaves
GROUP_GAP = 1.0    # extra gap after a sibling group
BLOCK_GAP = 2.4    # extra gap between founder blocks

# --- time-warped x-axis ---
PER_YEAR    = 0.85   # x units per calendar year (sets how "linear" the axis is)
MIN_COL_GAP = 8.0    # columns never closer than this (room for label boxes and arrows)
MAX_COL_GAP = 9.0    # columns never farther than this (cap dead space)

col_years = sorted({G.nodes[n]["birth_year"] for n in G.nodes})
xcol = {col_years[0]: 0.0}
for y0, y1 in zip(col_years, col_years[1:]):
    gap = np.clip((y1 - y0) * PER_YEAR, MIN_COL_GAP, MAX_COL_GAP)
    xcol[y1] = xcol[y0] + gap

def year_to_x(year):
    "Interpolate the warp for years between event columns (e.g. statehood, 2000)."
    return float(np.interp(year, col_years, [xcol[y] for y in col_years]))

def wrap(name, width=12):
    "Break a long hyphenated district name across lines so labels stay narrow."
    if len(name) <= width:
        return name
    lines, cur = [], ""
    for part in name.split("-"):
        cand = part if not cur else f"{cur}-{part}"
        if len(cand) > width and cur:
            lines.append(cur + "-"); cur = part
        else:
            cur = cand
    lines.append(cur)
    return "\n".join(lines)

# total label lines = wrapped-name lines + one id line
label_lines = {n: wrap(G.nodes[n]["name"]).count("\n") + 2 for n in G.nodes}

# primary-parent spanning tree (drop the secondary DAG edges for positioning)
tree = nx.DiGraph()
tree.add_nodes_from(G.nodes)
for v, u in primary_parent.items():
    tree.add_edge(u, v)

# --- founder block order: keep both parents of each shared child adjacent ---   # EDIT
ROOT_ORDER = ["Bastar", "Bilaspur", "Rajnandgaon", "Raigarh", "Raipur", "Surguja", "Durg"]
rank = {name: i for i, name in enumerate(ROOT_ORDER)}
roots_ordered = sorted(roots, key=lambda n: rank.get(G.nodes[n]["name"], len(ROOT_ORDER)))

def tidy(tree, roots):
    """Post-order y-sweep; x comes from each node's birth-year column.

    Also returns the y-extent of each founder's block, used to shade
    alternating background bands.
    """
    pos, counter, spans = {}, [0.0], {}
    def place(n):
        kids = list(tree.successors(n))
        if not kids:                                  # leaf: reserve room for its label
            half = 0.5 * label_lines[n] + 0.35
            counter[0] += half
            y = counter[0]
            counter[0] += half + LEAF_STEP - 1.0
        else:                                         # internal: centre over children
            # Place every child first, then sit this node at their mean height,
            # so a parent always appears vertically centred on its subtree.
            child_ys = []
            for child in kids:
                place(child); child_ys.append(pos[child][1])
            y = sum(child_ys) / len(child_ys); counter[0] += GROUP_GAP
        pos[n] = (xcol[G.nodes[n]["birth_year"]], y)

    # Each founder's subtree gets a contiguous vertical band, recorded in `spans`
    # so the figure can draw a separator between families.
    for root in roots:
        band_start = counter[0]
        place(root)
        spans[root] = (band_start, counter[0])
        counter[0] += BLOCK_GAP
    return pos, spans

pos, block_spans = tidy(tree, roots_ordered)
ymax = max(y for _, y in pos.values())
pos = {n: (x, ymax - y) for n, (x, y) in pos.items()}    # flip: first founder on top
block_spans = {r: (ymax - hi, ymax - lo) for r, (lo, hi) in block_spans.items()}

def equalize_fans(tree, pos, roots):
    """Even out the vertical fan of every parent's children.

    Post-order pass: for each parent, keep the first and last child where the
    sweep put them, re-space the interior children evenly between them (moving
    each child's whole subtree rigidly), then centre the parent on the span
    midpoint. Rigid shifts keep every subtree internally consistent.
    """
    def shift(n, dy):
        x, y = pos[n]
        pos[n] = (x, y + dy)
        for c in tree.successors(n):
            shift(c, dy)

    def visit(n):
        kids = list(tree.successors(n))
        for c in kids:
            visit(c)
        if kids:
            order = sorted(kids, key=lambda c: pos[c][1])
            lo, hi = pos[order[0]][1], pos[order[-1]][1]
            if len(kids) > 2:
                step = (hi - lo) / (len(kids) - 1)
                for i, c in enumerate(order):
                    shift(c, lo + i * step - pos[c][1])
            pos[n] = (pos[n][0], 0.5 * (lo + hi))

    for r in roots:
        visit(r)

equalize_fans(tree, pos, roots_ordered)
len(pos)

pos_base = dict(pos)   # frozen baseline; values are immutable tuples, shallow copy is enough

# %%
# --- manual nudges: edit freely and re-run this cell; it never accumulates ---   # EDIT
NUDGE = {                      # single node, data units, positive = up
    ("Koriya", 2022):    +1.5,
    ("Manendragarh-Chirmiri-Bharatpur", 2022):  -1.5,
    ("Durg", 2012):    +2.0,
    ("Balod", 2012):  +1.0,
    ("Rajnandgaon", 2022):  +4.0,
    ("Khairagarh-Chhuikhadan-Gandai", 2022):  +2.5,
    ("Sarangarh-Bilaigarh", 2022):  -1.0,
    ("Bijapur", 2007):  -1.0,
    ("Bilaspur", 2020):  +1.0,
    ("Sukma", 2012):  -1.0,
    ("Sakti", 2022):  -1.0,
    ("Mungeli", 2012):  +3.0,
    ("Surguja", 2012):  +1.0,
    ("Balrampur", 2012):  -1.0,
}
NUDGE_SUBTREE = {              # node + all its descendants move together
    ("Dantewada", 2007): -2.0,
    ("Bilaspur", 2012):  +3.0,
}

pos = dict(pos_base)           # <-- the key line: restart from the clean layout

by_name = {}
for n in G.nodes:
    by_name.setdefault(G.nodes[n]["name"], []).append(n)

def resolve(key):
    name, year = key if isinstance(key, tuple) else (key, None)
    hits = [n for n in by_name.get(name, [])
            if year is None or G.nodes[n]["birth_year"] == year]
    assert len(hits) == 1, f"{key!r} matches {len(hits)} nodes — qualify with (name, year)"
    return hits[0]

def shift_subtree(n, dy):
    x, y = pos[n]
    pos[n] = (x, y + dy)
    for c in tree.successors(n):
        shift_subtree(c, dy)

for key, dy in NUDGE.items():
    n = resolve(key)
    pos[n] = (pos[n][0], pos[n][1] + dy)
for key, dy in NUDGE_SUBTREE.items():
    shift_subtree(resolve(key), dy)

# %% [markdown]
# ## 5. Draw the network
#
# Nodes are now **rounded label boxes** (flowchart style) rather than circles with
# text squeezed inside — the box grows with the text, so the font is ~1.5× larger.
# Fill colour still encodes the naming case (Okabe–Ito palette); a **bold black
# border** marks the two multi-parent districts. All split edges — including
# second-parent edges — are uniform gray arrows; second-parent edges keep a gentle
# curve purely to avoid crossing other boxes, and they stay short because
# `ROOT_ORDER` places the two co-parent blocks side by side.
#
# Arrow endpoints are clipped per edge to the width of the source/target label box
# (`half_w`), so arrowheads land just outside each box.

# %%
# Reads: the layout (pos), OKABE, LABEL_SIZE, ARROW_*, FIG_* from the parameters
# cell. No in-figure title: the caption carries it. Label boxes are sized in
# points, so LABEL_SIZE is the one knob that changes how crowded the tree looks.
FONT = LABEL_SIZE

fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT))
# The axes fill the canvas so the saved width equals FIG_WIDTH (the manuscript's
# placement width); bbox_inches='tight' would otherwise trim the default margins.
fig.subplots_adjust(left=0.01, right=0.99, top=0.995, bottom=0.05)

# Year columns as faint vertical guides.
for yr in col_years:
    LINES['year_guides'].vline(ax, xcol[yr])

# --- statehood marker (the Coarse events) ---
x_state = year_to_x(2000)
# The line is named in the legend ("Statehood (2000)"); an in-plot label
# collided with the Durg arrows at this size, so there is none.
LINES['statehood'].vline(ax, x_state, ymax=1.01)

# --- labels (defined before edges: box widths set per-edge arrow margins) ---
labels = {n: f"{wrap(G.nodes[n]['name'])}" for n in G.nodes}

def half_w(n):
    "Approximate half-width of node n's label box, in points."
    longest = max(len(s) for s in labels[n].split("\n"))
    return 0.5 * longest * FONT * 0.55 + 5     # 0.55 em average glyph width (Avenir Next Medium)

# --- edges: uniform gray arrows; second-parent edges only differ by a slight
# --- curve so they dodge other boxes (identity is carried by the bold border)
for u, v, edge_attrs in G.edges(data=True):
    nx.draw_networkx_edges(
        G, pos, edgelist=[(u, v)], ax=ax, edge_color=OKABE["edge"],
        width=ARROW_WIDTH, arrows=True, arrowsize=ARROW_SIZE, arrowstyle="-|>",
        # A second-parent edge is bowed rather than coloured differently: colour
        # already encodes name-keeping, and the bold border carries identity.
        connectionstyle=("arc3,rad=0.18" if edge_attrs["secondary"]
                         else "arc3,rad=0.0"),
        node_size=0,
        min_source_margin=half_w(u) + 2, min_target_margin=half_w(v) + 5)

# --- nodes as rounded label boxes, grouped by (fill, border) style ---
def style(n):
    """Return (fill, border colour, border width) for one node.

    Fill encodes origin: founder / kept a parent's name / entirely new. Border
    encodes whether the district has MORE THAN ONE parent, which is the case a
    name-based match cannot represent at all.
    """
    fill = (OKABE["founder"] if G.nodes[n]["is_founder"]
            else OKABE["kept"] if G.nodes[n]["kept_name"] else OKABE["new"])
    has_multiple_parents = G.in_degree(n) > 1
    return (fill,
            "black" if has_multiple_parents else "#555555",
            1.0 if has_multiple_parents else 0.4)

groups = {}
for n in G.nodes:
    groups.setdefault(style(n), []).append(n)
for (fc, ec, lw), nodes in groups.items():
    nx.draw_networkx_labels(
        G, pos, labels={n: labels[n] for n in nodes}, ax=ax, font_size=FONT,
        bbox=dict(boxstyle="round,pad=0.25", fc=fc, ec=ec, lw=lw))   # EDIT: box padding

# --- time axis: year ticks on the bottom ---
ax.set_xticks([xcol[y] for y in col_years])
ax.set_xticklabels(col_years)
ax.tick_params(axis="x", length=2.5, color="0.4")
ax.set_xlabel("Boundary change year (axis compressed between distant events)", labelpad=6)

#Added because networkx was not showing the x-axis ticks and labels in the notebook
ax.tick_params(bottom=True, labelbottom=True)
# secax = ax.secondary_xaxis("top")
# secax.set_xticks([xcol[y] for y in col_years])
# secax.set_xticklabels(col_years, fontsize=13)
# secax.tick_params(axis="x", length=4, color="0.4")
# secax.spines["top"].set_color("0.4")

ax.set_yticks([])
for s in ("left", "right"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("0.4")

# Set limits for the x and y axes based on the positions of the nodes, with some padding
xs = [x for x, _ in pos.values()]
ys = [y for _, y in pos.values()]
ax.set_xlim(min(xs) - 0.6 * MIN_COL_GAP, max(xs) + 1.1 * MIN_COL_GAP)
ax.set_ylim(min(ys) - BLOCK_GAP, max(ys) + BLOCK_GAP)

legend = [
    Patch(facecolor=OKABE["founder"], edgecolor="#555", label="1991 Madhya Pradesh district"),
    Patch(facecolor=OKABE["new"],     edgecolor="#555", label="New-name child district"),
    Patch(facecolor=OKABE["kept"],    edgecolor="#555", label="Name-preserving child district"),
    Patch(facecolor="white", edgecolor="black", linewidth=1.0,
          label="Multi-parent district"),
    Line2D([0], [0], color=OKABE["edge"], lw=ARROW_WIDTH, label="Split event"),   # networkx edges; not a Line
]
if LINES['statehood'].show:
    legend.append(LINES['statehood'].handle())
# Below the axis in three columns, where nothing can be covered.
ax.legend(handles=legend, loc=LEGEND_LOC, ncol=3, bbox_to_anchor=(0.5, -0.045),
          frameon=False)
ax.grid(False)

pc.save_figure(fig, "chhattisgarh_network", lines=LINES)   # out/figures, the manuscript's name
plt.show()

# %% [markdown]
# ## 7. Export the graph
#
# Write the graph to GraphML (Gephi/Cytoscape-readable) and print the founder →
# first-generation edges as a sanity check.

# %%
out_graphml = OUT_DIR / "chhattisgarh_lineage.graphml"
nx.write_graphml(G, out_graphml)
print("wrote", out_graphml)

print("\n1991 founders and their direct children:")
for root in sorted(roots, key=lambda n: G.nodes[n]["name"]):
    kids = [f"{G.nodes[c]['name']} ({G.nodes[c]['short_id']})"
            for c in G.successors(root)]
    print(f"  {G.nodes[root]['name']:12s} ({G.nodes[root]['short_id']}) -> "
          + ", ".join(kids))

# %%
