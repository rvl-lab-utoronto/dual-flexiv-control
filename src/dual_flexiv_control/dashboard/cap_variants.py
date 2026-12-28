"""What the variant agent does, on the Sim tab: its findings on the rollout shown, and the family of
simulator variants it grows (``real2sim/variants.py``). Reads what the agent's service wrote; starts nothing."""

from __future__ import annotations

import json
from pathlib import Path

from .stx import esc

_DOING = {"working": "The agent is working on this rollout…", "failed": "The agent's session on this rollout ended early",
          "waiting": "The agent could not start on this rollout and will try again"}


def _load(path: Path) -> dict:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def read(runtime: Path, launch: str | None) -> dict:
    """The population as last written down, and the session on ``launch``."""
    root = Path(runtime) / "agent" / "sim" / "variants"
    return {"population": _load(root / "summary.json"),
            "session": _load(root / "sessions" / f"{launch}.json") if launch and launch.isalnum() else {}}


def _clock(t: float) -> str:
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def findings(session: dict) -> str:
    """What the agent made of one rollout. Each finding is a button that takes the player to its moment."""
    status = session.get("status")
    if not status:
        return ""
    out = ["<h3>What the agent found</h3>"]
    if status != "completed":
        reason = session.get("reason")
        out.append(f"<p>{esc(_DOING.get(status, status))}{esc(': ' + reason) if reason else ''}</p>")
        return "".join(out)
    out.append(f"<p>{esc(session.get('summary') or '')}</p>")
    for row in session.get("findings") or []:
        out.append(f'<button type="button" class="cap-variant-finding" data-seek="{float(row["t"]):.2f}">'
                   f'<b>{_clock(row["t"])}</b><span>{esc(row["saw"])}<small>{esc(row["cause"])}</small></span></button>')
    before, after = session.get("leader_before"), session.get("leader_after")
    if before is not None and after is not None:
        out.append(f"<p>{'Variant ' + str(after) + ' took the lead from variant ' + str(before) if before != after else 'Variant ' + str(after) + ' still leads'} after this session.</p>")
    return "".join(out)


def _settings(settings: dict) -> str:
    return ", ".join(f"{name.replace('_', ' ')} {value:g}" for group in ("physics", "light")
                     for name, value in (settings.get(group) or {}).items())


def _scores(row: dict) -> str:
    if row["iou"] is None:
        return "not tested yet"
    text = f"IoU {row['iou']:.3f}" + ("" if row["dists"] is None else f" · DISTS {row['dists']:.3f}")
    gain = (row.get("against_parent") or {}).get("iou")
    if gain:
        text += f" · {gain['gain']:+.3f} IoU against {row['parent']}" + ("" if gain["error"] is None else f" (± {gain['error']:.3f})")
    if row["measured"] < row["of"]:
        text += f" · on {row['measured']} of {row['of']} rollouts"
    return text


def family(population: dict) -> str:
    """Every variant under the one it came from."""
    rows = population.get("variants") or []
    if not rows:
        return "<p>The agent has not started yet. It works on every real rollout that ends from now on.</p>"
    under: dict = {}
    for row in rows:
        under.setdefault(row["parent"], []).append(row)

    def branch(parent) -> str:
        items = []
        for row in under.get(parent, []):
            pruned = row.get("pruned")
            kind = " is-pruned" if pruned else " is-leader" if row["leader"] else ""
            items.append(
                f'<li><div class="cap-variant{kind}"><strong>Variant {row["id"]}{" · leads" if row["leader"] else " · pruned" if pruned else ""}</strong>'
                f'<span>{esc(_scores(row))}</span><p>{esc(row["idea"])}</p>'
                + (f'<small>{esc(_settings(row["settings"]))}</small>' if _settings(row["settings"]) else "")
                + (f'<p>Pruned: {esc(pruned["reason"])}</p>' if pruned else "") + f"</div>{branch(row['id'])}</li>")
        return f"<ul>{''.join(items)}</ul>" if items else ""

    notes = population.get("notes") or ""
    return f'<div class="cap-variants">{branch(None)}</div>' + (f"<h3>The agent's notes to itself</h3><p>{esc(notes)}</p>" if notes else "")
