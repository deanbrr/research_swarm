"""The trial ledger: an append-only record of every evaluation the swarm ran.

Why it exists.  A swarm that tests thousands of ideas against the same data is
a multiple-testing machine: the best of N noisy backtests looks good by
construction.  Any honest claim about the winner therefore needs N, and N is
exactly what ad-hoc research loses.  Here it cannot be lost, because the only
way to obtain a score is to go through the evaluator runner, and the runner
writes the ledger.

Two views of every evaluation are kept:

``ledger/evals/E….json``   the public view: what the calling agent was told.
                          For held-out splits this is deliberately coarse.
``.host/evals/E….json``    the private view: raw score, metrics and (in
                          ``.host/series``) the per-unit scores.  Only the host
                          commands (gate, vault, certify, ledger stats) read it.
"""

from __future__ import annotations

from typing import Any

from .paths import RunPaths
from .util import SwarmError, append_record, load_record, load_records, now_iso, read_json, read_json_retry, write_json_atomic


class Ledger:
    def __init__(self, paths: RunPaths) -> None:
        self.paths = paths

    # ----------------------------------------------------------------- evaluations
    def evals(self) -> list[dict]:
        return load_records(self.paths.evals, "E")

    def get(self, eval_id: str) -> dict | None:
        return load_record(self.paths.evals, eval_id)

    def private(self, eval_id: str) -> dict | None:
        return load_record(self.paths.host_evals, eval_id)

    def series(self, eval_id: str) -> dict | None:
        for d in (self.paths.host_series, self.paths.series):
            p = d / f"{eval_id}.json"
            if p.exists():
                return read_json_retry(p)
        return None

    def record(self, public: dict, private: dict, series: dict | None, series_is_public: bool) -> dict:
        """Publish one evaluation.  Returns the stored public record (with its id)."""

        def build(rec_id: str) -> dict:
            rec = {"id": rec_id, "ts": now_iso()}
            rec.update(public)
            return rec

        stored = append_record(self.paths.evals, "E", build)
        full = dict(stored)
        full.update(private)
        write_json_atomic(self.paths.host_evals / f"{stored['id']}.json", full)
        if series is not None:
            target = self.paths.series if series_is_public else self.paths.host_series
            write_json_atomic(target / f"{stored['id']}.json", series)
        return stored

    def find(self, cand_id: str, split: str, valid_only: bool = True) -> list[dict]:
        out = []
        for e in self.evals():
            if e.get("cand_id") == cand_id and e.get("split") == split and (e.get("valid") or not valid_only):
                out.append(e)
        return out

    # ------------------------------------------------------------------------ gates
    def gates(self, private: bool = False) -> list[dict]:
        """Gate records.  ``private`` (host only) returns the host's own copies, which hold the full statistics."""
        public = load_records(self.paths.gates, "G")
        if not private:
            return public
        out = []
        for g in public:
            full = read_json(self.paths.host / "gates" / f"{g['id']}.json", default=None)
            out.append(full or g)
        return out

    def host_gates(self) -> list[dict] | None:
        """The host's copies of every gate record, or None for a run made before the host kept copies.

        The records under ``ledger/gates`` are what agents read; they can be read by anyone and, on a
        shared machine, written by anyone.  Decisions that matter (who the champion is, which candidates
        already had their one attempt) are taken from these copies instead.
        """
        d = self.paths.host / "gates"
        if not d.is_dir():
            # a run whose host keeps its own champion pointer is a current run that simply has no gate yet
            return [] if (self.paths.host / "champion.json").exists() else None
        return load_records(d, "G")

    def record_gate(self, payload: dict, private: dict | None = None) -> dict:
        """Append a gate record.  The public record is ``payload``; the host keeps the full one (``private`` or the same)."""
        def build(rec_id: str) -> dict:
            rec = {"id": rec_id, "ts": now_iso()}
            rec.update(payload)
            return rec

        rec = append_record(self.paths.gates, "G", build, width=3)
        full = {"id": rec["id"], "ts": rec["ts"]}
        full.update(private if private is not None else payload)
        (self.paths.host / "gates").mkdir(parents=True, exist_ok=True)
        write_json_atomic(self.paths.host / "gates" / f"{rec['id']}.json", full)
        return rec

    def gate_tested(self) -> dict[str, str]:
        """Candidates that already had a confirmation attempt and were not released: cand_id -> gate id.

        A candidate gets one attempt.  Offering it again on the next fresh slice until it passes is the
        multiple-testing mistake the fresh slices exist to prevent.
        """
        out: dict[str, str] = {}
        for g in (self.host_gates() if self.host_gates() is not None else self.gates()):
            for r in g.get("challengers", []):
                if r.get("outcome") != "released" and r.get("cand_id"):
                    out.setdefault(r["cand_id"], g["id"])
        return out

    def consumed_slices(self) -> dict[str, str]:
        """confirmation slice -> the gate that spent it."""
        out: dict[str, str] = {}
        for g in self.gates():
            if g.get("slice") and g.get("consumes_slice", True):
                out.setdefault(g["slice"], g["id"])
        return out

    # ----------------------------------------------------------------- sealed audit
    def log_sealed(self, **event: Any) -> dict:
        def build(rec_id: str) -> dict:
            rec = {"id": rec_id, "ts": now_iso()}
            rec.update(event)
            return rec

        return append_record(self.paths.sealed_log, "S", build)

    def sealed_events(self) -> list[dict]:
        return load_records(self.paths.sealed_log, "S")

    def vault_opens(self) -> list[dict]:
        return [s for s in self.sealed_events() if s.get("role") == "vault" and s.get("granted") and s.get("event") == "vault_open"]

    # --------------------------------------------------------------------- champion
    def champion(self) -> dict | None:
        """The incumbent.  Read from the host's own pointer; ``context/champion.json`` is a copy for agents."""
        host = read_json(self.paths.host / "champion.json", default=None)
        return host if host is not None else read_json(self.paths.champion, default=None)

    def set_champion(self, cand_id: str, round_no: int, gate_id: str | None, note: str = "") -> dict:
        cur = self.champion() or {"history": []}
        history = list(cur.get("history", []))
        entry = {"cand_id": cand_id, "since_round": round_no, "gate_id": gate_id, "ts": now_iso(), "note": note}
        history.append(entry)
        new = {"cand_id": cand_id, "since_round": round_no, "gate_id": gate_id, "history": history,
               "baseline_cand_id": cur.get("baseline_cand_id", cand_id)}
        self.paths.host.mkdir(parents=True, exist_ok=True)
        write_json_atomic(self.paths.host / "champion.json", new)
        write_json_atomic(self.paths.champion, new)
        return new

    def derived_champion(self) -> str | None:
        """Who the champion must be according to the host's gate records: the last release, else the baseline."""
        cur = self.champion() or {}
        champion = cur.get("baseline_cand_id")
        for g in (self.host_gates() or []):
            if g.get("decision") == "released" and g.get("champion_after"):
                champion = g["champion_after"]
        return champion

    # ----------------------------------------------------------------------- trials
    def trials(self, split: str) -> list[dict]:
        """One private record per DISTINCT valid candidate evaluated on ``split`` (first evaluation wins)."""
        seen: dict[str, dict] = {}
        for e in self.evals():
            if e.get("split") != split or not e.get("valid"):
                continue
            cid = e.get("cand_id")
            if cid in seen:
                continue
            priv = self.private(e["id"])
            if priv is not None:
                seen[cid] = priv
        return list(seen.values())

    def trial_matrix(self, split: str):
        """(cand_ids, unit_ids, T x N array of per-unit scores) over units shared by every trial."""
        import numpy as np

        trials = self.trials(split)
        cols: list[tuple[str, dict[str, float]]] = []
        for t in trials:
            s = self.series(t["id"])
            if not s or not s.get("unit_scores"):
                continue
            ids = s.get("unit_ids") or list(range(len(s["unit_scores"])))
            cols.append((t["cand_id"], dict(zip([str(i) for i in ids], s["unit_scores"]))))
        if not cols:
            return [], [], np.zeros((0, 0))
        order = [str(i) for i in (self.series(trials[0]["id"]) or {}).get("unit_ids", [])] or list(cols[0][1])
        shared = [u for u in order if all(u in c for _, c in cols)]
        mat = np.array([[c[u] for _, c in cols] for u in shared], dtype=float) if shared else np.zeros((0, len(cols)))
        return [cid for cid, _ in cols], shared, mat

    def seat_selection_history(self, seat: str, split: str) -> list[dict]:
        return [e for e in self.evals() if e.get("seat") == seat and e.get("split") == split and e.get("valid")]

    def stage_selection_candidates(self, seat: str, stage: str | None, split: str) -> set[str]:
        return {
            e.get("cand_id") for e in self.evals()
            if e.get("seat") == seat and e.get("stage") == stage and e.get("split") == split and e.get("purpose") == "explore"
        }

    def round_selection_candidates(self, seat: str, split: str, since_ts: str | None) -> set[str]:
        """Distinct candidates a seat has scored on the selection split since the last round was closed."""
        return {
            e.get("cand_id") for e in self.evals()
            if e.get("seat") == seat and e.get("split") == split and e.get("purpose") == "explore"
            and (since_ts is None or str(e.get("ts", "")) > since_ts)
        }

    def summary(self, contract: dict) -> dict:
        evals = self.evals()
        sp = contract["splits"]
        by_split: dict[str, dict] = {}
        for e in evals:
            d = by_split.setdefault(e.get("split", "?"), {"calls": 0, "valid": 0, "distinct_candidates": set()})
            d["calls"] += 1
            if e.get("valid"):
                d["valid"] += 1
                d["distinct_candidates"].add(e.get("cand_id"))
        for d in by_split.values():
            d["distinct_candidates"] = len(d["distinct_candidates"])
        gates = self.gates()
        sealed = self.sealed_events()
        return {
            "evaluations": len(evals),
            "by_split": by_split,
            "selection_trials": by_split.get(sp.get("selection") or "", {}).get("distinct_candidates", 0),
            "gates": len(gates),
            "released": sum(1 for g in gates if g.get("decision") == "released"),
            "flat": sum(1 for g in gates if g.get("decision") == "flat"),
            "confirm_slices_total": len(sp.get("confirm") or []),
            "confirm_slices_consumed": len(self.consumed_slices()),
            "sealed_access_granted": sum(1 for s in sealed if s.get("granted")),
            "sealed_access_denied": sum(1 for s in sealed if not s.get("granted")),
            "vault_opens": len(self.vault_opens()),
        }


def require(value: Any, message: str) -> Any:
    if value is None:
        raise SwarmError(message)
    return value
