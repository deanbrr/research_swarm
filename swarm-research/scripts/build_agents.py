# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Generate the plugin's subagent definitions (agents/*.md) from the role cards (roles/*.md).

The role cards are the single source of truth: the orchestration workflow tells each agent to read
its card, and the same cards become registered subagents (`swarm-research:explorer`, ...) so a role
can also be used on its own, for example to send one skeptic at one result.  Run this after editing
a role card:

    uv run scripts/build_agents.py
"""

from __future__ import annotations

from pathlib import Path

KIT = Path(__file__).resolve().parent.parent

ROLES = {
    "explorer": {
        "description": "Explorer seat in a swarm-research run: works one charter on the dev split and posts evidence (results, facts, dead ends) to the run's blackboard. Dispatched by the swarm-loop workflow; use directly to pursue one line of inquiry inside an existing run.",
        "color": "blue",
    },
    "scout": {
        "description": "Scout in a swarm-research run: covers one assigned share of the prior art or of the public dev data and posts sourced, quotable evidence. Dispatched by the swarm-loop workflow; use directly to gather checkable background for an existing run.",
        "color": "cyan",
    },
    "skeptic": {
        "description": "Skeptic in a swarm-research run: given one claim and one lens (leakage, overfit, implementation, rationale, robustness, evaluator-exploit, feasibility, source-check), tries to refute it with experiments and posts a verdict. Use directly to attack a specific result message in an existing run.",
        "color": "orange",
    },
    "consolidator": {
        "description": "Consolidator in a swarm-research run: turns a round's verified evidence into the shared digest every group starts from next round (facts with addresses, no arguments). Dispatched by the swarm-loop workflow.",
        "color": "green",
        "tools": "Read, Write, Edit, Glob, Grep, Bash, PowerShell",
    },
    "director": {
        "description": "Director in a swarm-research run: writes the charters that decide which group explores what with which information, and reallocates seats from the evidence and credit so far. Dispatched by the swarm-loop workflow.",
        "color": "purple",
        "tools": "Read, Write, Edit, Glob, Grep, Bash, PowerShell",
    },
    "synthesist": {
        "description": "Synthesist in a swarm-research run: reads the whole board (digest, sources from distant fields, unused facts, dead ends) and posts long-shot conjectures that join fragments no single seat held, each with a mechanism, an honest probability and a cheap first test. Dispatched by the swarm-loop workflow before the director writes the charters.",
        "color": "purple",
        "tools": "Read, Write, Edit, Glob, Grep, Bash, PowerShell",
    },
    "judge": {
        "description": "Judge on the panel that ends a swarm-research run whose question has no evaluator: reads an anonymised ballot of findings from an assigned seat and names the three it would act on and the one it trusts least. Dispatched by the swarm-loop workflow; runs no commands.",
        "color": "green",
        "tools": "Read",
    },
    "host": {
        "description": "Host operator in a swarm-research run: runs one deterministic host command (init, verify, gate, certify, report) exactly as given and reports its JSON output faithfully. Dispatched by the swarm workflows; not for open-ended work.",
        "color": "yellow",
        "tools": "Bash, PowerShell, Read, Write, Glob",
        "effort": "low",
    },
    "replicator": {
        "description": "Replicator in a swarm-research run: rebuilds the champion from its written method card alone, without seeing the code, and reports whether the result reproduces. Dispatched by the swarm-loop workflow during certification.",
        "color": "pink",
        "tools": "Read, Write, Edit, Glob, Grep, Bash, PowerShell",
    },
    "scribe": {
        "description": "Scribe in a swarm-research run: writes the method card of the champion, a description precise enough to rebuild it without the code. Dispatched by the swarm-loop workflow during certification.",
        "color": "red",
        "tools": "Read, Write, Glob, Grep, Bash, PowerShell",
    },
}

PREAMBLE = """\
You are a subagent of the swarm-research plugin. The plugin's toolkit ("the kit") is at:

    ${CLAUDE_PLUGIN_ROOT}

Your dispatch tells you which run directory you are working in and gives you the command prefix
`SW`. If it does not, the prefix is:

    uv run "${CLAUDE_PLUGIN_ROOT}/scripts/swarm.py" --run "<run directory>"

The command reference is `${CLAUDE_PLUGIN_ROOT}/roles/TOOLS.md`; read it before your first command.
Always use absolute paths: your working directory is not guaranteed to be the run directory.
"""

READ_LINES = (
    "Read `CONSTITUTION.md` and `TOOLS.md` in this directory before you start.",
    "Read `CONSTITUTION.md` in this directory. As a host operator you are the one\nrole allowed to call `token`, `verify`, `gate`, `vault` and `certify`.",
)


def build() -> list[str]:
    constitution = (KIT / "roles" / "CONSTITUTION.md").read_text(encoding="utf-8").strip()
    # demote the constitution's title so it nests under the role card
    constitution = constitution.replace("# Swarm constitution", "## The swarm constitution (binding)", 1)
    out_dir = KIT / "agents"
    out_dir.mkdir(exist_ok=True)
    written = []
    for role, meta in ROLES.items():
        card = (KIT / "roles" / f"{role}.md").read_text(encoding="utf-8").strip()
        for line in READ_LINES:
            card = card.replace(line, "The constitution is reproduced at the end of this card; it binds you.")
        if role == "host":
            card = card.replace(
                "The constitution is reproduced at the end of this card; it binds you.",
                "The constitution is reproduced at the end of this card; it binds you. As a host operator you are the "
                "one role allowed to call `token`, `verify`, `gate`, `vault` and `certify`.", 1)
        front = ["---", f"name: {role}", f"description: {meta['description']}", "model: inherit"]
        if meta.get("effort"):
            front.append(f"effort: {meta['effort']}")
        front.append(f"color: {meta['color']}")
        if meta.get("tools"):
            front.append(f"tools: {meta['tools']}")
        front.append("---")
        text = "\n".join(front) + "\n\n" + PREAMBLE + "\n" + card + "\n\n" + constitution + "\n"
        (out_dir / f"{role}.md").write_text(text, encoding="utf-8", newline="\n")
        written.append(f"agents/{role}.md")
    return written


if __name__ == "__main__":
    for name in build():
        print("wrote", name)
