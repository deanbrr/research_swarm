# /// script
# requires-python = ">=3.10"
# dependencies = ["quickjs>=1.19"]
# ///
"""Syntax-check and dry-run the workflow scripts without spending a token.

A workflow script is plain JavaScript that the Workflow tool runs in an async context with a few
injected functions (agent, parallel, pipeline, phase, log) and globals (args, budget).  This check
compiles each script as the body of an async function in QuickJS, so a syntax error (the classic
one is an apostrophe inside a single-quoted string) is caught here rather than at launch, and then
runs it against stub agents to exercise the control flow:

    uv run tests/check_workflows.py

The stubs return schema-shaped placeholder objects, so this checks that the script runs to
completion and returns an object for a few argument sets; it says nothing about what real agents do.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import quickjs

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from swarmlab.auth import fingerprint, seat_key  # noqa: E402

SECRET = "0123456789abcdef0123456789abcdef"  # the stub preflight agent "reads" this from <run>/.host/seat_secret

KIT = Path(__file__).resolve().parent.parent

HARNESS = r"""
globalThis.__calls = [];
globalThis.__logs = [];
globalThis.__prompts = {};
function __fill(schema, label) {
  // build a placeholder object that satisfies a JSON schema, steering a few fields so the loop advances
  if (!schema) return 'ok';
  if (schema.type === 'object') {
    const o = {};
    for (const k of Object.keys(schema.properties || {})) o[k] = __fill(schema.properties[k], label + '.' + k);
    return o;
  }
  if (schema.type === 'array') {
    // one element, except that a director can be made to return two charters (the second becomes group B)
    return (globalThis.__two_groups && /\.charters$/.test(label)) ? [__fill(schema.items, label), __fill(schema.items, label)] : [__fill(schema.items, label)];
  }
  if (schema.type === 'boolean') {
    if (/seat_keys$/.test(label)) return !globalThis.__no_keys;
    if (globalThis.__fails && /\.ok$/.test(label) && new RegExp(globalThis.__fails).test(label)) return false;   // a host step that reports failure
    if (/\.recorded$/.test(label)) return !globalThis.__lead_unrecorded;
    return /(^|\.)(ok|created|evaluator_intact|measured)$/.test(label) || (!!globalThis.__also_true && new RegExp(globalThis.__also_true).test(label));
  }
  if (schema.type === 'integer' && /rounds_completed$/.test(label)) return globalThis.__rounds_done || 0;
  if (schema.type === 'integer' && /foreign_runs$/.test(label)) return globalThis.__foreign_runs || 0;
  if (schema.type === 'integer' && /looked_before$/.test(label)) return globalThis.__looked_before || 0;
  if (schema.type === 'integer') return /confirm_left|fresh_slices_left/.test(label) ? 2 : (/rounds_completed|flat_streak|refuted/.test(label) ? 0 : 1);
  if (schema.type === 'number') return 0.5;
  if (schema.enum) return schema.enum[0];
  if (/seat_secret$/.test(label)) return globalThis.__no_keys ? '' : (globalThis.__secret || '');
  if (/seat_key_fingerprint$/.test(label)) return globalThis.__no_keys ? '' : (globalThis.__fingerprint || '');
  if (/regime$/.test(label)) return globalThis.__regime || 'statistical';
  if (/\.verdict$/.test(label)) return globalThis.__verdict !== undefined ? globalThis.__verdict : 'level';
  if (/domain$/.test(label)) return 'finance';
  if (/\.error$/.test(label)) return '';
  if (/does_without$/.test(label) && globalThis.__does_without !== undefined) return globalThis.__does_without;
  if (/decision$/.test(label)) return globalThis.__decision || 'released';
  if (/\.group$/.test(label)) return 'A';
  if (/\.ballot\.id$/.test(label)) return 'F1';
  if (/\.ballot\.text$/.test(label)) return 'A finding stated as one full sentence.';
  if (/\.top$/.test(label)) return 'F1';
  if (/least_trusted$/.test(label)) return 'F1';
  if (/\.ranking$/.test(label)) return 'F1';
  if (/champion_after|cand_id|champion_cand_id$/.test(label)) return 'abc123def456';
  return 'x';
}
async function agent(prompt, opts) {
  opts = opts || {};
  if (typeof prompt !== 'string' || !prompt.length) throw new Error('agent() called with an empty prompt');
  if (/undefined|\[object Object\]|NaN/.test(prompt)) globalThis.__logs.push('SUSPECT PROMPT (' + (opts.label || '?') + '): contains undefined / [object Object] / NaN');
  globalThis.__calls.push({ label: opts.label || '', phase: opts.phase || '', chars: prompt.length, schema: !!opts.schema });
  globalThis.__prompts[opts.label || ''] = prompt;
  return __fill(opts.schema, opts.label || 'agent');
}
async function parallel(thunks) {
  const out = [];
  for (const t of thunks) { try { out.push(await t()); } catch (e) { out.push(null); } }
  return out;
}
async function pipeline(items, ...stages) {
  const out = [];
  for (let i = 0; i < items.length; i++) {
    let v = items[i];
    try { for (const st of stages) v = await st(v, items[i], i); out.push(v); } catch (e) { globalThis.__logs.push('PIPELINE STAGE THREW: ' + e); out.push(null); }
  }
  return out;
}
function phase(t) { globalThis.__calls.push({ phase_marker: t }); }
function log(m) { globalThis.__logs.push(String(m)); }
const budget = { total: null, spent: () => globalThis.__calls.length * 1000, remaining: () => Infinity };
"""


def check(path: Path, arg_sets: list[tuple[str, dict, dict]]) -> list[str]:
    problems: list[str] = []
    src = path.read_text(encoding="utf-8")
    m = re.match(r"\s*export const meta = (\{.*?\n\})\n", src, re.S)
    if not m:
        return [f"{path.name}: does not start with `export const meta = {{...}}`"]
    body = src[m.end():]
    ctx = quickjs.Context()
    try:
        meta = ctx.eval(f"JSON.stringify({m.group(1)})")
        meta = json.loads(meta)
    except quickjs.JSException as exc:
        return [f"{path.name}: meta block does not parse: {exc}"]
    for key in ("name", "description"):
        if not meta.get(key):
            problems.append(f"{path.name}: meta.{key} is missing")
    declared = {p["title"] for p in meta.get("phases", []) if isinstance(p, dict)}
    used = set(re.findall(r"phase\('([^']+)'\)", body)) | set(re.findall(r"phase: '([^']+)'", body))
    if used - declared:
        problems.append(f"{path.name}: phases used but not declared in meta: {sorted(used - declared)}")
    for forbidden in ("Date.now(", "Math.random(", "new Date()", "import(", "require("):
        if forbidden in body:
            problems.append(f"{path.name}: uses {forbidden} which the workflow runtime rejects")
    if "??" in body or "?." in body:
        problems.append(f"{path.name}: uses ?? or ?. ; keep to conservative syntax")

    for label, args, tweaks in arg_sets:
        ctx = quickjs.Context()
        ctx.eval(HARNESS)
        ctx.eval(f"globalThis.__secret = {json.dumps(SECRET)}; globalThis.__fingerprint = {json.dumps(fingerprint(SECRET))};")
        for k, v in tweaks.items():
            ctx.eval(f"globalThis.{k} = {json.dumps(v)};")
        ctx.eval(f"globalThis.args = {json.dumps(args)};")
        try:
            ctx.eval("globalThis.__main = async function() {\n" + body + "\n};")
        except quickjs.JSException as exc:
            problems.append(f"{path.name}: SYNTAX ERROR: {exc}")
            break
        ctx.eval("globalThis.__result = undefined; globalThis.__error = undefined;"
                 "globalThis.__main().then(r => { globalThis.__result = JSON.stringify(r === undefined ? null : r); })"
                 ".catch(e => { globalThis.__error = String(e && e.stack || e); });")
        for _ in range(100000):
            if not ctx.execute_pending_job():
                break
        err = ctx.eval("globalThis.__error")
        res = ctx.eval("globalThis.__result")
        calls = json.loads(ctx.eval("JSON.stringify(globalThis.__calls)"))
        logs = json.loads(ctx.eval("JSON.stringify(globalThis.__logs)"))
        n_agents = sum(1 for c in calls if "label" in c)
        if err:
            problems.append(f"{path.name} [{label}]: threw: {err[:400]}")
            continue
        if res is None:
            problems.append(f"{path.name} [{label}]: did not finish")
            continue
        out = json.loads(res)
        prompts = json.loads(ctx.eval("JSON.stringify(globalThis.__prompts)"))
        keyed = not tweaks.get("__no_keys") and path.name == "swarm-loop.js" and isinstance(out, dict) and out.get("ok")
        if keyed:
            # the script's own SHA-256 / HMAC must agree with Python's for every identity it hands out
            host_key = seat_key(SECRET, "host")
            for agent_label, text in prompts.items():
                named = re.search(r"^YOUR SEAT ID: (\S+)", text, re.M)
                if agent_label == "host:preflight":
                    if "--key" in text or named:
                        problems.append(f"{path.name} [{label}]: the preflight prompt carries a key")
                    continue
                if agent_label.startswith("judge:"):
                    # a judge reads a ballot and answers: it gets no key, no command prefix and nothing of the run's secrets
                    if "--key" in text or named or SECRET in text or "swarm.py" in text:
                        problems.append(f"{path.name} [{label}]: {agent_label} was given a key or a command prefix; judges get neither")
                    continue
                if not named:
                    problems.append(f"{path.name} [{label}]: {agent_label} has no identity in a run with seat keys")
                    continue
                staged = re.search(r"^YOUR STAGE ID: (\S+)", text, re.M)
                expected = seat_key(SECRET, named.group(1), staged.group(1) if staged else None)
                wanted = f"--key {expected}" + (f" --stage {staged.group(1)}" if staged else "")
                if wanted not in text:
                    problems.append(f"{path.name} [{label}]: the prefix of {named.group(1)} is not `{wanted}` (swarmlab.auth.seat_key)")
                if agent_label.endswith(" blind") or " build" in agent_label:
                    if not staged:
                        problems.append(f"{path.name} [{label}]: explorer {agent_label} was given a key that is not bound to its stage")
                    elif seat_key(SECRET, named.group(1)) in text:
                        problems.append(f"{path.name} [{label}]: explorer {agent_label} was also given its stage-free key")
                if agent_label.startswith("host:") != (named.group(1) == "host"):
                    problems.append(f"{path.name} [{label}]: {agent_label} acts as '{named.group(1)}'")
                if named.group(1) != "host" and host_key in text:
                    problems.append(f"{path.name} [{label}]: {agent_label} was handed the HOST key")
                if SECRET in text:
                    problems.append(f"{path.name} [{label}]: {agent_label} was handed the seat secret")
                bare = [ln for ln in text.splitlines() if 'swarm.py" --run' in ln and "--key" not in ln]
                if bare:
                    problems.append(f"{path.name} [{label}]: {agent_label} shows a command without its key: {bare[0][:120]}")
                if "host_token" in text or "token --seat" in text:
                    problems.append(f"{path.name} [{label}]: {agent_label} is told to handle the host token in a run with seat keys")
            seats = [re.search(r"^YOUR SEAT ID: (\S+)", t, re.M).group(1) for t in prompts.values() if re.search(r"^YOUR SEAT ID: (\S+)", t, re.M)]
            dup = sorted({x for x in seats if x != "host" and seats.count(x) > 1 and x.startswith("skeptic")})
            if dup:
                problems.append(f"{path.name} [{label}]: two reviewers share a seat (and so a directory and a budget): {dup}")
        elif path.name == "swarm-ladder.js" and isinstance(out, dict) and out.get("ok") and out.get("mode") == "pool":
            # a pool alone: no swarm run exists, so nothing may carry a key, and the check is the one host command
            check_prompt = prompts.get("host:pool", "")
            first = f'--run "{args["independent_run"]}/agent-01"'
            if f"{first} ladder --pool-only --independent" not in check_prompt or f"{first} token --seat host" not in check_prompt:
                problems.append(f"{path.name} [{label}]: the pool check must run `ladder --pool-only` under the token of the pool's first run")
            if "host:grade" in prompts:
                problems.append(f"{path.name} [{label}]: a pool alone has no swarm to grade")
            if any("--key" in t or SECRET in t for t in prompts.values()):
                problems.append(f"{path.name} [{label}]: a key or a seat secret appears although no swarm run is involved")
            if f'init-many --contract "{args["contract"]}"' not in prompts.get("host:preflight", ""):
                problems.append(f"{path.name} [{label}]: the pool must be created from the contract that was passed")
            if sum(1 for k in prompts if k.startswith("independent")) != args.get("agents", 8):
                problems.append(f"{path.name} [{label}]: the pool did not launch one agent per requested seat")
            # what the script makes of the host's verdict: three words it knows, written any way; anything else is no verdict
            said = str(tweaks.get("__verdict", "level")).strip().lower()
            known = said in ("apart", "unclear", "level")
            want = {"verdict": said if known else None, "measured": known, "agents_differ": (said == "apart") if known else None}
            got = {k: out.get(k) for k in want}
            if got != want:
                problems.append(f"{path.name} [{label}]: the host said {tweaks.get('__verdict', 'level')!r}; expected {want}, got {got}")
            if not known and not any("verdict" in w for w in out.get("warnings") or []):
                problems.append(f"{path.name} [{label}]: a verdict the script does not know must be warned about")
            exact = tweaks.get("__regime") == "exact"
            if ("scores nothing" in check_prompt) != exact or ("distinct_scores" in (out.get("spread") or {})) != exact:
                problems.append(f"{path.name} [{label}]: the pool check's prompt and result must follow the regime of the problem")
        elif path.name == "swarm-ladder.js" and isinstance(out, dict) and out.get("ok") and not tweaks.get("__no_keys"):
            grade = prompts.get("host:grade", "")
            if f"--key {seat_key(SECRET, 'host')} ladder" not in grade or "token --seat" in grade:
                problems.append(f"{path.name} [{label}]: the grading step must run `ladder` with the swarm run's host key")
            for agent_label, text in prompts.items():
                if agent_label.startswith("independent") and ("--key" in text or SECRET in text):
                    problems.append(f"{path.name} [{label}]: an independent agent was handed a key of the swarm run")
        elif tweaks.get("__no_keys") and isinstance(out, dict) and out.get("ok"):
            if any("--key " in t for t in prompts.values()):
                problems.append(f"{path.name} [{label}]: a key appears in a run without seat keys")
            if not any("token --seat host" in t for k, t in prompts.items() if k.startswith("host:verify")):
                problems.append(f"{path.name} [{label}]: without seat keys the host operator must be told how to get the token")
        suspects = [x for x in logs if x.startswith(("SUSPECT", "PIPELINE STAGE THREW"))]
        for s in suspects[:5]:
            problems.append(f"{path.name} [{label}]: {s}")
        if label == "a wrongly copied seat secret" and not (isinstance(out, dict) and out.get("ok") is False and out.get("stage") == "preflight"):
            problems.append(f"{path.name} [{label}]: a secret that does not match the run's fingerprint must stop the run at preflight")
        if label == "a wing id that is not one" and not (isinstance(out, dict) and out.get("ok") is False and out.get("stage") == "arguments"):
            problems.append(f"{path.name} [{label}]: a wing id outside 2..9 must be refused before anything starts")
        if label == "neither a swarm run nor a contract" and not (isinstance(out, dict) and out.get("ok") is False and out.get("stage") == "arguments"):
            problems.append(f"{path.name} [{label}]: with nothing to grade and no contract the script must stop at its arguments")
        if label == "a directory for the pool that holds other runs" and not (
                isinstance(out, dict) and out.get("ok") is False and out.get("stage") == "preflight"
                and not any(k.startswith("independent") for k in prompts)):
            problems.append(f"{path.name} [{label}]: a pool directory with other runs in it must stop before any agent is started")
        if label == "a pool in which held-out data had been looked at" and not any("held-out" in w for w in (out or {}).get("warnings") or []):
            problems.append(f"{path.name} [{label}]: earlier looks at held-out data in the pool's runs must be warned about")
        if label.startswith("a pool") and not label.startswith("a pool check that fails") and not (
                isinstance(out, dict) and out.get("ok") and out.get("mode") == "pool"):
            problems.append(f"{path.name} [{label}]: a contract without a swarm run must run the pool check")
        if label == "a pool check that fails" and not (isinstance(out, dict) and out.get("ok") is False and out.get("stage") == "pool"):
            problems.append(f"{path.name} [{label}]: a pool check that reports failure must not be returned as a success")
        if label == "a contract that is not a path" and not (isinstance(out, dict) and out.get("ok") is False and out.get("stage") == "arguments"):
            problems.append(f"{path.name} [{label}]: a contract argument that is not a path must stop the script at its arguments")
        if label == "both a swarm run and a contract":
            if not (isinstance(out, dict) and out.get("ok") and out.get("mode") != "pool" and "host:grade" in prompts):
                problems.append(f"{path.name} [{label}]: with a swarm run the ladder is graded; a contract beside it must not turn it into a pool check")
            elif not any("contract" in w for w in out.get("warnings") or []):
                problems.append(f"{path.name} [{label}]: an ignored contract argument must be warned about")
        if label.startswith("wide") and isinstance(out, dict) and out.get("ok"):
            if any(" build" in c.get("label", "") for c in calls):
                problems.append(f"{path.name} [{label}]: the wide preset ran an exchange stage")
        if path.name == "swarm-loop.js" and isinstance(out, dict) and out.get("ok"):
            names = [c.get("label") or "" for c in calls]

            def need(wanted, why):
                for w in wanted:
                    if w not in names:
                        problems.append(f"{path.name} [{label}]: {why}: no agent labelled '{w}'")

            def never(prefixes, why):
                bad = [n for n in names if n.startswith(tuple(prefixes))]
                if bad:
                    problems.append(f"{path.name} [{label}]: {why}: {bad[:4]}")

            if label == "standard, flat rounds":
                need(["scout:data", "scout:field plan", "research:field 1", "scout:field gaps", "research:field gap 1", "scout:field synthesis",
                      "scout:far-field plan", "scout:far-field synthesis"], "deep research must plan, read, close gaps and synthesise each web share")
                need(["synthesist:r1", "synthesist:r2", "research:request r2 1"], "every round needs leap conjectures, and later rounds the research the director asks for")
                d2 = prompts.get("director:r2", "")
                if "HOW ALIKE LAST ROUND'S LINES TURNED OUT" not in d2 or "context/diversity-r1.json" not in d2:
                    problems.append(f"{path.name} [{label}]: the next round's director must be told how alike the last round's lines were")
                if "HOW ALIKE LAST ROUND" in prompts.get("director:r1", ""):
                    problems.append(f"{path.name} [{label}]: the first round has no earlier lines to report")
            elif label.startswith("wide over three rounds"):
                # independent lines for several rounds: each later round has its own director, and its briefs name the
                # incumbent's code, so a line can restart from the leader without any exchange stage
                need(["director:r2", "director:r3"], "the wide preset must run every round it is given")
                later = [t for k, t in prompts.items() if k.endswith(" blind") and "r3e1" in t]
                if not later or not all("INCUMBENT" in t and "/candidates/" in t for t in later):
                    problems.append(f"{path.name} [{label}]: a later round's seats must be told where the incumbent's code is")
            elif label.startswith("quick research"):
                need(["scout:field", "scout:far-field"], "quick research is one scout per web share")
                never(["research:"], "quick research must not start researchers")
            elif label == "web off":
                need(["scout:data"], "the data scout runs without the web")
                never(["scout:f", "research:"], "nothing may use the web when web is off")
            elif label == "research only":
                need(["scout:field synthesis"], "a research-only run still does the research")
                never(["synthesist:", "director:", "host:certify"], "stop_after scout must stop before the charters")
            elif label == "research and charters only":
                need(["synthesist:r1", "director:r1"], "stop_after direct runs the leap step and the director")
                never(["host:verify", "host:gate", "host:certify"], "stop_after direct must not explore, gate or certify")
                if any(" blind" in n for n in names):
                    problems.append(f"{path.name} [{label}]: stop_after direct started explorers")
                if not out.get("charters_planned"):
                    problems.append(f"{path.name} [{label}]: stop_after direct must return the planned charters")
            elif label == "no leap step":
                never(["synthesist:"], "leaps = 0 switches the synthesist off")
            elif label == "an existing codebase":
                need(["scout:data", "scout:codebase"], "a named codebase gets its own scout on top of the preset's")
                working = [name for name in prompts if name.startswith(("scout:", "synthesist:", "director:", "skeptic:")) or " blind" in name or " build" in name]
                missing = [name for name in working if "EXISTING CODEBASE:      C:/work/repo" not in prompts[name]]
                if not working or missing:
                    problems.append(f"{path.name} [{label}]: every working agent must be told where the codebase is and that it is read-only: {missing[:4]}")
            elif label == "judgment regime":
                need(["challenger:A", "consolidator:ballot", "judge:judge.1.1", "judge:judge.1.2", "judge:judge.1.3", "host:panel tally", "consolidator:findings"],
                     "a run without an evaluator ends in challengers, a ballot, judges, a counted vote and written findings")
                never(["host:certify", "host:verify", "host:gate", "host:lead"], "a run without an evaluator verifies, gates and certifies nothing")
                pan = out.get("panel") or {}
                if pan.get("ranking") != ["F1"] or pan.get("judges") != 3 or "same model" not in str(pan.get("limits")):
                    problems.append(f"{path.name} [{label}]: the result must carry the panel's ranking, the number of judges and the limits: {str(pan)[:200]}")
                t = prompts.get("host:panel tally", "")
                if '"votes":[{"judge":"judge.1.1"' not in t or "panel tally --ballot" not in t:
                    problems.append(f"{path.name} [{label}]: the host must be handed the votes verbatim and count them with `panel tally`")
                w = prompts.get("consolidator:findings", "")
                if "tmp/panel-answer.md" not in w or "panel publish --file" not in w or "Do not write that file yourself" not in w:
                    problems.append(f"{path.name} [{label}]: the written findings are drafted under a neutral name and published by the host")
                b = prompts.get("consolidator:ballot", "")
                if "nothing that shows which group it came from" not in b:
                    problems.append(f"{path.name} [{label}]: the ballot must be built without authors")
                if any("GROUP A" in prompts[n] for n in prompts if n.startswith("judge:")):
                    problems.append(f"{path.name} [{label}]: a judge was shown which group wrote a finding")
                scored_only = [n for n in prompts if "DIFFERENT STARTS" in prompts[n] or "YOUR GROUP DOES WITHOUT" in prompts[n] or "diversity --round" in prompts[n]]
                if scored_only:
                    problems.append(f"{path.name} [{label}]: a run without an evaluator has no incumbent, gate or dev split: the rules about leads and the measurement do not belong in it: {scored_only[:3]}")
            elif label == "constraints bind everyone":
                working = [n for n in prompts if n.startswith(("scout:", "synthesist:", "director:")) or " blind" in n or " build" in n]
                missing = [n for n in working if "daily data only" not in prompts[n]]
                if not working or missing:
                    problems.append(f"{path.name} [{label}]: a constraint (scope) must reach every working agent: {missing[:4]}")
                leaked = [n for n in prompts if "costs matter most" in prompts[n] and not n.startswith("director:")]
                if leaked or "costs matter most" not in prompts.get("director:r1", "") or "exactly ONE group" not in prompts.get("director:r1", ""):
                    problems.append(f"{path.name} [{label}]: the owner's hypothesis goes to the director alone, to be given to one group: {leaked[:4]}")
                if "The owner's hypothesis is outside this rule" not in prompts.get("director:r1", ""):
                    problems.append(f"{path.name} [{label}]: the director must be told that no other charter names the owner's hypothesis, not even as something to do without")
            elif label == "smoke":
                c = prompts.get("consolidator:r1", "")
                if "CAVEATS POOLED FROM THIS ROUND" not in c or "section 9" not in c:
                    problems.append(f"{path.name} [{label}]: what the seats could not check must be pooled for the digest")
                v = prompts.get("host:verify r1", "")
                if "wing wait --round 1 --timeout 540" not in v or "wing close --round 1" not in v or "--expect" in v:
                    problems.append(f"{path.name} [{label}]: before it verifies, the lead settles whether other sessions joined (and expects none unless told)")
                # how different the lines are: planned by the director, kept by the seats, measured by the host
                if v.find("diversity --round 1 --save") < v.find(" verify --round 1") or "diversity --round 1 --save" not in v:
                    problems.append(f"{path.name} [{label}]: after verifying, the host measures how alike the seats' candidates were and saves it")
                d = prompts.get("director:r1", "")
                if "DIFFERENT STARTS" not in d or "does_without" not in d or "at most half of the groups" not in d:
                    problems.append(f"{path.name} [{label}]: the director must be told to give the lines different starts, not only different topics")
                if "outside this rule" in d:
                    problems.append(f"{path.name} [{label}]: the owner's hypothesis is mentioned to the director although there is none")
                blind = prompts.get("A.1 r1 blind", "")
                if "YOUR GROUP DOES WITHOUT (the whole round, every stage): x." not in blind or "do not bring a candidate that contains it" not in blind:
                    problems.append(f"{path.name} [{label}]: a seat must be told what its group does without, as an instruction")
                if "scout evidence (--channel scout)" not in blind:
                    problems.append(f"{path.name} [{label}]: the blind stage leaves the scouts' evidence readable")
                if "YOUR GROUP DOES WITHOUT" not in prompts.get("A.1 r1 build", ""):
                    problems.append(f"{path.name} [{label}]: what a group does without applies in the exchange stage too")
                lines = ((out.get("rounds") or [{}])[0] or {}).get("lines") or {}
                if lines.get("summary") != "x" or lines.get("measured") is not True or "first_drafts_one_idea" not in lines:
                    problems.append(f"{path.name} [{label}]: the result must carry the host's measurement of the round's lines: {str(lines)[:160]}")
                if any("no charter names anything" in x for x in logs):
                    problems.append(f"{path.name} [{label}]: warned that no charter does without anything although every charter named something")
                groups = ((out.get("rounds") or [{}])[0] or {}).get("groups") or [{}]
                if groups[0].get("does_without") != "x":
                    problems.append(f"{path.name} [{label}]: the result must say what each group did without")
                # what became of the round's lead: recorded by the host after the gate, from who held it and who did not
                ld = prompts.get("host:lead r1", "")
                if "lead save --round 1 --file" not in ld or "--brief" not in ld or '{"groups":[{"group":"A","does_without":true}]}' not in ld:
                    problems.append(f"{path.name} [{label}]: after the gate the host records what became of the round's lead, from who held it")
                if "host:lead r1" in names and "host:gate r1" in names and names.index("host:lead r1") < names.index("host:gate r1"):
                    problems.append(f"{path.name} [{label}]: the lead is recorded after the gate has decided, not before")
                kept = ((out.get("rounds") or [{}])[0] or {}).get("lead") or {}
                if kept.get("summary") != "x" or kept.get("recorded") is not True or "outcome" not in kept:
                    problems.append(f"{path.name} [{label}]: the result must carry what became of the round's lead: {str(kept)[:160]}")
                if any("the round's lead" in x for x in logs if x.startswith("WARNING")):
                    problems.append(f"{path.name} [{label}]: warned about the lead's record although it was written")
            elif label == "exact regime":
                never(["host:lead"], "a lead's fate is decided on held-out data: an exact run records none")
            elif label == "a restriction that begins with the word none":
                blind = prompts.get("A.1 r1 blind", "")
                if "YOUR GROUP DOES WITHOUT (the whole round, every stage): None of the scout's ranked features" not in blind:
                    problems.append(f"{path.name} [{label}]: a restriction that begins with 'None of ...' is a restriction, and the seat must be told it")
                ld = prompts.get("host:lead r1", "")
                if '{"groups":[{"group":"A","does_without":true}]}' not in ld or "ranked features" in ld or "f01" in ld:
                    problems.append(f"{path.name} [{label}]: the host operator is handed who did without the lead, and none of the director's wording")
            elif label == "a lead record that was not written":
                if not any("the record of the round's lead was not written" in x for x in logs):
                    problems.append(f"{path.name} [{label}]: a record that was not written must be said out loud")
                kept = ((out.get("rounds") or [{}])[0] or {}).get("lead") or {}
                if kept.get("recorded") is not False:
                    problems.append(f"{path.name} [{label}]: the result must say that the record was not written: {str(kept)[:160]}")
            elif label == "a lead step that fails":
                if not any("what became of the round's lead was not recorded (no reason given)" in x for x in logs):
                    problems.append(f"{path.name} [{label}]: a failed lead step must be said out loud, with a reason or 'no reason given'")
                first = (out.get("rounds") or [{}])[0] or {}
                if first.get("lead") is not None or (first.get("gate") or {}).get("decision") != "released" or out.get("releases") != 1:
                    problems.append(f"{path.name} [{label}]: a failed lead step must leave the gate's decision and the release as they were")
                need(["host:certify"], "a failed lead step does not stop the run")
            elif label == "a director who names nothing to do without":
                shown = [n for n in prompts if "YOUR GROUP DOES WITHOUT" in prompts[n]]
                if shown:
                    problems.append(f"{path.name} [{label}]: 'nothing', with or without a reason after it, is not a restriction to show a seat: {shown[:3]}")
                if not any("no charter names anything" in x for x in logs):
                    problems.append(f"{path.name} [{label}]: a round in which no charter does without anything must be said out loud")
                groups = ((out.get("rounds") or [{}])[0] or {}).get("groups") or [{}]
                if groups[0].get("does_without") != "":
                    problems.append(f"{path.name} [{label}]: 'nothing' must be recorded as no restriction")
                never(["host:lead"], "a round in which no charter does without anything has no lead to record")
            elif label == "two groups, each doing without something":
                need(["A.1 r1 blind", "B.1 r1 blind"], "two charters give two groups")
                if any("no charter names anything" in x for x in logs):
                    problems.append(f"{path.name} [{label}]: warned although both charters named something to do without")
                if "YOUR GROUP DOES WITHOUT" not in prompts.get("B.1 r1 blind", ""):
                    problems.append(f"{path.name} [{label}]: the second group must be told what it does without")
            elif label == "a wing session":
                need(["host:wing next after r0 try 1", "host:wing join r1", "director:r1", "A2.1 r1 blind", "host:wing done r1"],
                     "a wing waits for a round, joins it, charters its own groups, explores and reports done")
                never(["host:verify", "host:gate", "host:certify", "host:champion", "consolidator:", "scout:", "synthesist:", "skeptic:"],
                      "a wing does not scout, verify, consolidate, gate or certify")
                d = prompts.get("director:r1", "")
                if "YOUR SEAT ID: director.w2" not in d or "YOU DIRECT WING 2" not in d or "--seat director " in d:
                    problems.append(f"{path.name} [{label}]: the wing's director is director.w2, is told it directs a wing, and never acts as the lead's director")
                if "counting the lead session's groups as well as yours" not in d:
                    problems.append(f"{path.name} [{label}]: a wing's director shares an unconfirmed lead out over all sessions' groups, not only its own")
                if out.get("wing") != "2" or out.get("rounds_run") != 1:
                    problems.append(f"{path.name} [{label}]: the wing's result must say which wing it was and how many rounds it worked: {str(out)[:200]}")
            elif label == "a lead that expects wings":
                v = prompts.get("host:verify r1", "")
                if "wing wait --round 1 --expect 2 --timeout 540" not in v:
                    problems.append(f"{path.name} [{label}]: wings: 2 must make the lead wait for two wings to join")
                if "MORE SESSIONS: 2 wing session(s)" not in prompts.get("director:r1", ""):
                    problems.append(f"{path.name} [{label}]: the lead director must be told that wings will add groups")
                if "wing finish" not in prompts.get("host:certify", ""):
                    problems.append(f"{path.name} [{label}]: the lead must tell the wings when the run is over")
            elif label == "continuing a run: the vault stays sealed":
                need(["director:r2"], "a continued run goes on with the next round")
                never(["host:certify", "scout:"], "a continued run neither scouts again nor opens the vault unasked")
                if "context/diversity-r1.json exists" not in prompts.get("director:r2", ""):
                    problems.append(f"{path.name} [{label}]: a continued run points its director at the saved measurement of the last round's lines")
                if "sealed" not in str(out.get("vault")):
                    problems.append(f"{path.name} [{label}]: the result must say that the vault was left sealed")
            elif label == "continuing a run and certifying":
                need(["director:r2", "host:certify"], "certify: true on a continued run opens the vault at the end")
                if "certify: true" not in prompts.get("host:certify", ""):
                    problems.append(f"{path.name} [{label}]: the certify step must be told on whose authority it opens the vault")
        print(f"  {path.name} [{label}]: ok={out.get('ok') if isinstance(out, dict) else out!r}, {n_agents} agent calls, "
              f"{len(logs)} log lines" + (f", stage={out.get('stage')}" if isinstance(out, dict) and out.get('stage') else ""))
    return problems


def main() -> int:
    kit, run = "C:/kit", "C:/runs/demo"
    loop_args = {"kit": kit, "run": run, "contract": "C:/p/contract.json"}
    pool_args = {"kit": kit, "contract": "C:/problems/demo/contract.json", "independent_run": "C:/runs/demo-pool", "agents": 4}
    sets = {
        "swarm-loop.js": [
            ("no args", {}, {}),
            ("smoke", dict(loop_args, scale="smoke"), {}),
            ("standard, flat rounds", dict(loop_args, scale="standard"), {"__decision": "flat"}),
            ("exact regime", dict(loop_args, scale="smoke"), {"__regime": "exact"}),
            ("judgment regime", dict(loop_args, scale="smoke"), {"__regime": "judgment"}),
            ("args as a JSON string", json.dumps(dict(loop_args, scale="smoke", focus="costs matter")), {}),
            ("custom sizes, no certify", dict(loop_args, groups=4, seats=3, rounds=2, stages=3, certify=False, scout=False), {}),
            ("wide: independent lines, no exchange", dict(loop_args, scale="wide"), {}),
            ("wide over three rounds: no exchange stage in any of them", dict(loop_args, scale="wide", rounds=3), {}),
            ("a run without seat keys", dict(loop_args, scale="smoke"), {"__no_keys": True}),
            ("a wrongly copied seat secret", dict(loop_args, scale="smoke"), {"__secret": "f" * 32}),
            ("quick research: one scout per web share", dict(loop_args, scale="standard", research="quick"), {}),
            ("web off", dict(loop_args, scale="standard", web=False), {}),
            ("research only", dict(loop_args, scale="wide", stop_after="scout"), {}),
            ("research and charters only", dict(loop_args, scale="wide", stop_after="direct"), {}),
            ("no leap step", dict(loop_args, scale="smoke", leaps=0), {}),
            ("an existing codebase", dict(loop_args, scale="smoke", codebase="C:\\work\\repo"), {}),
            ("continuing a run: the vault stays sealed", dict(kit=kit, run=run, scale="smoke"), {"__rounds_done": 1}),
            ("continuing a run and certifying", dict(kit=kit, run=run, scale="smoke", certify=True), {"__rounds_done": 1}),
            ("constraints bind everyone", dict(loop_args, scale="smoke", scope="daily data only", focus="costs matter most"), {}),
            ("a director who names nothing to do without", dict(loop_args, scale="smoke"),
             {"__does_without": "Nothing (this group holds the round's most attractive lead)", "__two_groups": True}),
            ("two groups, each doing without something", dict(loop_args, scale="smoke"), {"__two_groups": True}),
            ("a restriction that begins with the word none", dict(loop_args, scale="smoke"),
             {"__does_without": "None of the scout's ranked features (f01 above all)"}),
            ("a lead record that was not written", dict(loop_args, scale="smoke"), {"__lead_unrecorded": True}),
            ("a lead step that fails", dict(loop_args, scale="smoke"), {"__fails": "^host:lead"}),
            ("a wing session", dict(kit=kit, run=run, scale="smoke", wing=2, rounds=1), {"__also_true": "open$"}),
            ("a lead that expects wings", dict(loop_args, scale="smoke", wings=2), {"__also_true": "ready$"}),
            ("a wing id that is not one", dict(kit=kit, run=run, wing=12), {}),
        ],
        "swarm-ladder.js": [
            ("no args", {}, {}),
            ("swarm not certified yet", {"kit": kit, "swarm_run": run, "independent_run": "C:/runs/demo-ind", "agents": 4, "swarm_tokens": 50000}, {}),
            ("statistical, certified swarm", {"kit": kit, "swarm_run": run, "independent_run": "C:/runs/demo-ind", "agents": 4, "swarm_tokens": 50000},
             {"__also_true": "vault_opened$"}),
            ("exact regime", {"kit": kit, "swarm_run": run, "independent_run": "C:/runs/demo-ind"}, {"__regime": "exact"}),
            ("a pool alone, before any swarm", dict(pool_args), {}),
            ("a pool whose agents are apart, as a host might write it", dict(pool_args), {"__verdict": " Apart"}),
            ("a pool that is unclear", dict(pool_args), {"__verdict": "unclear"}),
            ("a pool with a verdict the script does not know", dict(pool_args), {"__verdict": "same"}),
            ("a pool on an exact problem", dict(pool_args, agents=2), {"__regime": "exact"}),
            ("a pool check that fails", dict(pool_args), {"__fails": "^host:pool"}),
            ("a directory for the pool that holds other runs", dict(pool_args), {"__foreign_runs": 1}),
            ("a pool in which held-out data had been looked at", dict(pool_args), {"__looked_before": 2}),
            ("a contract that is not a path", {"kit": kit, "contract": 5, "independent_run": "C:/runs/demo-pool"}, {}),
            ("both a swarm run and a contract", {"kit": kit, "swarm_run": run, "contract": "C:/problems/demo/contract.json",
                                                "independent_run": "C:/runs/demo-ind", "agents": 4, "swarm_tokens": 50000},
             {"__also_true": "vault_opened$"}),
            ("neither a swarm run nor a contract", {"kit": kit, "independent_run": "C:/runs/demo-pool"}, {}),
        ],
    }
    problems: list[str] = []
    for name, arg_sets in sets.items():
        path = KIT / "workflows" / name
        if not path.exists():
            problems.append(f"missing workflow: {name}")
            continue
        problems += check(path, arg_sets)
    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print("  -", p)
        return 1
    print("\nall workflow scripts parse and run to completion against stub agents")
    return 0


if __name__ == "__main__":
    sys.exit(main())
