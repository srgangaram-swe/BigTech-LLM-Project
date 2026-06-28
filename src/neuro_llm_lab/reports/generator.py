"""Assemble a self-contained Markdown (and optional HTML) experiment report."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from neuro_llm_lab.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class ReportContext:
    """Everything the report needs, populated incrementally by the pipeline."""

    title: str = "neuro-llm-research-lab — Experiment Report"
    config: dict[str, Any] = field(default_factory=dict)
    hardware: dict[str, Any] = field(default_factory=dict)
    dataset: dict[str, Any] = field(default_factory=dict)
    results: list[dict[str, Any]] = field(default_factory=list)
    figures: list[dict[str, str]] = field(default_factory=list)
    ssl: dict[str, Any] = field(default_factory=dict)
    representation: dict[str, Any] = field(default_factory=dict)
    runtime_sec: float | None = None

    def add_result(self, name: str, metrics: dict[str, float], params: int | None = None) -> None:
        self.results.append({"name": name, "metrics": metrics, "params": params})

    def add_figure(self, caption: str, path: str | Path, rel_to: Path | None = None) -> None:
        path = Path(path)
        shown = path.relative_to(rel_to) if rel_to and rel_to in path.parents else path
        self.figures.append({"caption": caption, "path": str(shown)})


_METRIC_ORDER = [
    "accuracy",
    "f1_macro",
    "f1_weighted",
    "precision_macro",
    "recall_macro",
    "roc_auc_ovr",
]


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _results_table(results: list[dict[str, Any]]) -> str:
    if not results:
        return "_No model results recorded._\n"
    # Collect metric keys (strip split prefixes like ``test_``).
    rows = []
    metric_keys: list[str] = []
    for r in results:
        clean = {
            k.split("_", 1)[-1] if k.startswith(("test_", "val_")) else k: v
            for k, v in r["metrics"].items()
        }
        rows.append((r["name"], r.get("params"), clean))
        for k in clean:
            if k not in metric_keys:
                metric_keys.append(k)
    ordered = [m for m in _METRIC_ORDER if m in metric_keys] + [
        m for m in metric_keys if m not in _METRIC_ORDER
    ]
    header = "| model | params | " + " | ".join(ordered) + " |\n"
    sep = "|" + "---|" * (len(ordered) + 2) + "\n"
    body = ""
    for name, params, clean in rows:
        pstr = f"{params:,}" if isinstance(params, int) else "—"
        cells = " | ".join(_fmt(clean.get(m, "—")) for m in ordered)
        body += f"| {name} | {pstr} | {cells} |\n"
    return header + sep + body


def build_markdown(ctx: ReportContext) -> str:
    lines: list[str] = []
    add = lines.append
    add(f"# {ctx.title}\n")
    add(f"_Generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_\n")
    if ctx.runtime_sec is not None:
        add(f"_Total pipeline runtime: {ctx.runtime_sec:.1f}s_\n")

    add("## 1. Dataset\n")
    if ctx.dataset:
        for k, v in ctx.dataset.items():
            add(f"- **{k}**: {v}")
        add("")

    add("## 2. Preprocessing & Configuration\n")
    pre = ctx.config.get("preprocess", {})
    add(f"- Bandpass: {pre.get('bandpass')} Hz (order {pre.get('bandpass_order')})")
    add(f"- Notch: {pre.get('notch_hz')} Hz (Q={pre.get('notch_q')})")
    add(f"- Normalization: {pre.get('normalize')}")
    add(f"- Window: size {pre.get('window_size')}, stride {pre.get('window_stride')}\n")

    add("## 3. Models & Results\n")
    add(_results_table(ctx.results))
    add("")

    if ctx.ssl:
        add("## 4. Self-Supervised Pretraining\n")
        for k, v in ctx.ssl.items():
            add(f"- **{k}**: {_fmt(v)}")
        add("")

    if ctx.representation:
        add("## 5. Representation Quality\n")
        for k, v in ctx.representation.items():
            add(f"- **{k}**: {_fmt(v)}")
        add("")

    if ctx.figures:
        add("## 6. Figures\n")
        for fig in ctx.figures:
            add(f"**{fig['caption']}**\n")
            add(f"![{fig['caption']}]({fig['path']})\n")

    add("## 7. Hardware & Reproducibility\n")
    for k, v in ctx.hardware.items():
        add(f"- **{k}**: {v}")
    add(f"- **seed**: {ctx.config.get('seed')}")
    add("")

    add("## 8. Lessons Learned\n")
    add(_lessons_learned(ctx))

    add("## 9. Limitations\n")
    add(
        "- Data are **synthetic**; absolute accuracies do not transfer to real "
        "EEG/ECoG. The value is the *engineering pipeline*, not the numbers.\n"
        "- Single simulated 'subject distribution'; no cross-subject transfer eval.\n"
        "- Models are small (laptop-scale); attention/representation findings are "
        "illustrative.\n"
    )

    add("## 10. Future Work\n")
    add(
        "- Swap the synthetic loader for a public BCI dataset (BCI Competition IV, "
        "Temple EEG, or Neuralink-style intracortical data).\n"
        "- Scale pretraining (more data, larger context) and add distributed "
        "training (DDP/FSDP).\n"
        "- Online / streaming decoding with latency budgets; model compression "
        "(quantization, distillation) for on-device inference.\n"
    )
    return "\n".join(lines) + "\n"


def _lessons_learned(ctx: ReportContext) -> str:
    best = None
    for r in ctx.results:
        acc = next((v for k, v in r["metrics"].items() if k.endswith("accuracy")), None)
        if acc is not None and (best is None or acc > best[1]):
            best = (r["name"], acc)
    parts = []
    if best:
        parts.append(f"- Best test accuracy: **{best[1]:.3f}** ({best[0]}).")
    if ctx.representation.get("probe_accuracy") is not None:
        parts.append(
            f"- A linear probe on frozen embeddings reaches "
            f"{ctx.representation['probe_accuracy']:.3f} accuracy — evidence the "
            "self-supervised features are linearly decodable."
        )
    parts.append(
        "- The spatial ERD pattern (per-channel band-power) is the dominant "
        "class signal; handcrafted features already capture much of it, while the "
        "transformer adds value through learned temporal structure and transferable "
        "pretrained representations."
    )
    return "\n".join(parts) + "\n"


def _markdown_to_html(md: str, title: str) -> str:
    """Very small Markdown->HTML shim (headings, lists, images, tables, bold)."""
    import html
    import re

    html_lines = []
    in_list = False
    in_table = False
    for raw in md.splitlines():
        line = raw.rstrip()
        if line.startswith("|") and "---" in line:
            continue  # table separator
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if not in_table:
                html_lines.append("<table>")
                in_table = True
                html_lines.append(
                    "<tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in cells) + "</tr>"
                )
            else:
                html_lines.append(
                    "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in cells) + "</tr>"
                )
            continue
        elif in_table:
            html_lines.append("</table>")
            in_table = False

        img = re.match(r"!\[(.*?)\]\((.*?)\)", line)
        if img:
            if in_list:
                html_lines.append("</ul>")
                in_list = False
            html_lines.append(
                f'<img src="{img.group(2)}" alt="{html.escape(img.group(1))}" style="max-width:760px;">'
            )
            continue
        if line.startswith("# "):
            html_lines.append(f"<h1>{_inline(line[2:])}</h1>")
        elif line.startswith("## "):
            html_lines.append(f"<h2>{_inline(line[3:])}</h2>")
        elif line.startswith("### "):
            html_lines.append(f"<h3>{_inline(line[4:])}</h3>")
        elif line.startswith("- "):
            if not in_list:
                html_lines.append("<ul>")
                in_list = True
            html_lines.append(f"<li>{_inline(line[2:])}</li>")
        elif line == "":
            if in_list:
                html_lines.append("</ul>")
                in_list = False
        else:
            html_lines.append(f"<p>{_inline(line)}</p>")
    if in_list:
        html_lines.append("</ul>")
    if in_table:
        html_lines.append("</table>")
    body = "\n".join(html_lines)
    style = (
        "body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;"
        "max-width:860px;margin:40px auto;padding:0 16px;line-height:1.55;color:#1b1f24}"
        "table{border-collapse:collapse;margin:12px 0}td,th{border:1px solid #d0d7de;padding:6px 10px}"
        "th{background:#f6f8fa}code{background:#f6f8fa;padding:2px 4px;border-radius:4px}"
        "h1,h2{border-bottom:1px solid #eaecef;padding-bottom:.3em}"
    )
    return f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title><style>{style}</style></head><body>{body}</body></html>"


def _inline(text: str) -> str:
    import re

    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"`(.+?)`", r"<code>\1</code>", text)
    return text


def generate_report(ctx: ReportContext, out_dir: str | Path, fmt: str = "both") -> dict[str, Path]:
    """Write the report. ``fmt`` in {md, html, both}. Returns written paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md = build_markdown(ctx)
    written: dict[str, Path] = {}
    if fmt in ("md", "both"):
        p = out_dir / "report.md"
        p.write_text(md, encoding="utf-8")
        written["md"] = p
    if fmt in ("html", "both"):
        p = out_dir / "report.html"
        p.write_text(_markdown_to_html(md, ctx.title), encoding="utf-8")
        written["html"] = p
    # Always drop a machine-readable summary alongside.
    summary = {
        "title": ctx.title,
        "dataset": ctx.dataset,
        "results": ctx.results,
        "representation": ctx.representation,
        "ssl": ctx.ssl,
        "hardware": ctx.hardware,
        "runtime_sec": ctx.runtime_sec,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    logger.info("Report written -> %s", out_dir)
    return written
