"""The audit's node table, drawn as an ASCII grid with tabulate.

The compiler builds the table (`rocket-compiler/src/nodes.rs`) and hands it
over as JSON, the `nodes` and `unattributed_dispatches` members
`--report-json` also writes. One grid per graph: the module's, or each
shape-set body's. Each row is one node:

- **Decision**: the planner's verdict on it when it was a convolution or
  matmul candidate (or a contraction no matcher reads), its shape, and why.
- **On / Dispatches / Microkernels**: one line per dispatch that runs it --
  the device, the dispatch, and the IREE microkernels its code calls.
- **Layout in**: each input of its Rocket dispatches, where it comes from,
  and whether it is read in place (`packed`) or packed first (`dense`).

A column no row fills is left out. The audit prints only the totals of the
sections these columns replace, and whatever no node carries.
"""

from __future__ import annotations

import json

from tabulate import tabulate

TABLE_FORMAT = "grid"
# Wrap widths for the columns of prose; names are never wrapped.
DECISION_WIDTH = 46
LAYOUT_WIDTH = 40


def ran_on(row: dict) -> str:
    """`npu`, or for a node with no dispatch of its own `npu (folded)`, with
    a `?` when its device was guessed from a consumer."""
    device = row["device"]
    if device is None:
        return "(folded)"
    if not row["folded"]:
        return device
    return f"{device}{'?' if row['guessed'] else ''} (folded)"


def dispatch_name(site: dict) -> str:
    """The export, with its executable in front when the export's name does
    not carry it: a Rocket export is the same for every shape, and the
    executable names the variant."""
    executable, export = site["executable"], site["export"]
    if not executable or export.startswith(executable):
        return export
    return f"{executable}::{export}"


def dispatch_line(site: dict) -> str:
    """The dispatch, and what kind of site it is."""
    line = dispatch_name(site)
    if site["count"] > 1:
        line += f" x{site['count']}"
    if site["at_load"]:
        line += "  (at load)"
    if site["fused"]:
        line += "  (fused in)"
    return line


def _by_body(entries: list[dict]) -> dict[str | None, list[dict]]:
    grouped: dict[str | None, list[dict]] = {}
    for entry in entries:
        grouped.setdefault(entry["body"], []).append(entry)
    return grouped


def _heading(body: str | None, rows: list[dict]) -> str:
    listed = [r for r in rows if not r["constant"]]
    placed = [r for r in listed if not r["folded"] and r["device"] is not None]
    devices: dict[str, int] = {}
    for row in placed:
        devices[row["device"]] = devices.get(row["device"], 0) + 1
    on = ", ".join(f"{n} on the {device.upper()}"
                   for device, n in sorted(devices.items(), key=lambda d: d[0] != "npu"))
    where = f" in @{body}" if body else ""
    return (f"Nodes{where} ({len(listed)} ONNX node(s): {on or 'none placed'}, "
            f"{len(listed) - len(placed)} folded into a neighbour's dispatch; "
            f"{len(rows) - len(listed)} constant-only node(s) not listed):")


def _grid(columns: list[tuple[str, int | None, list[str]]]) -> str:
    """Columns of (header, wrap width, cells) as a grid, leaving out any
    column after the first three that no row fills. Every cell is text:
    tabulate would right-align a column it took for numbers."""
    kept = [c for i, c in enumerate(columns) if i < 3 or any(cell.strip() for cell in c[2])]
    rows = [list(cells) for cells in zip(*(c[2] for c in kept))]
    return tabulate(rows, headers=[c[0] for c in kept], tablefmt=TABLE_FORMAT,
                    disable_numparse=True, colalign=["left"] * len(kept),
                    maxcolwidths=[c[1] for c in kept])


def render(document: str) -> str:
    """The text `rocket audit` prints for the node table JSON."""
    data = json.loads(document)
    unattributed = _by_body(data["unattributed_dispatches"])
    out = []
    for body, rows in _by_body(data["nodes"]).items():
        listed = [row for row in rows if not row["constant"]]
        # tabulate strips a cell's leading empty lines, which would lift a
        # later dispatch's microkernels onto an earlier one's line: a
        # dispatch that calls none gets a `-` whenever the column is shown.
        none = "-" if any(s["ukernels"] for r in listed for s in r["dispatches"]) else ""

        def cells(cell, rows=listed):
            return [cell(row) for row in rows]

        out.append(_heading(body, rows))
        out.append(_grid([
            ("Node", None, cells(lambda r: r["name"])),
            ("Op", None, cells(lambda r: r["op_type"])),
            ("Runs on", None, cells(ran_on)),
            ("Decision", DECISION_WIDTH,
             cells(lambda r: "\n\n".join("\n".join(d["lines"]) for d in r["decisions"]))),
            ("On", None, cells(lambda r: "\n".join(s["device"] for s in r["dispatches"]))),
            ("Dispatches", None,
             cells(lambda r: "\n".join(dispatch_line(s) for s in r["dispatches"]))),
            ("Microkernels", None, cells(
                lambda r: "\n".join(", ".join(s["ukernels"]) or none for s in r["dispatches"]))),
            ("Layout in", LAYOUT_WIDTH,
             cells(lambda r: "\n".join(e["line"] for e in r["layout"]))),
        ]))
        orphans = unattributed.get(body, [])
        if orphans:
            out.append(f"{len(orphans)} dispatch(es) name no ONNX node "
                       "(compiler-made: layout, casts, initializers):")
            out.append(_grid([
                ("On", None, [s["device"] for s in orphans]),
                ("Dispatch", None, [dispatch_line(s) for s in orphans]),
                ("Location", None, [s["location"] for s in orphans]),
                ("Microkernels", None, [", ".join(s["ukernels"]) for s in orphans]),
            ]))
    return "\n".join(out) + "\n"


def show(document: str) -> None:
    """What `rocket audit` hands the compiler for its node table."""
    print(render(document), end="", flush=True)
