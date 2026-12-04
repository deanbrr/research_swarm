export const meta = {
  name: 'swarm-ladder',
  description: 'Equal-budget ladder: run independent agents (no communication) on a contracted problem and grade a finished swarm run against them - did the swarm beat the same compute spent independently? Given a contract and no swarm run, it reports how far apart the independent agents ended (the pool check).',
  whenToUse: 'After a swarm-loop run has a champion, to find out whether the swarm machinery earned its cost: needs the swarm run directory and a new directory for the independent arm. Or before a larger run, with the contract in place of the swarm run, to see whether separate attempts disagree on the problem at all.',
  phases: [
    { title: 'Preflight', detail: 'create the independent runs from the same frozen contract' },
    { title: 'Independent arm', detail: 'agents work alone: no blackboard, no shared context, no exchange' },
    { title: 'Grade', detail: 'the three rungs, on data neither arm touched; for a pool alone, how far apart its agents ended' },
  ],
}

let A = {}
try { A = (typeof args === 'string') ? JSON.parse(args) : ((args && typeof args === 'object') ? args : {}) } catch (e) { A = {} }
// Two uses.  With swarm_run: grade a finished swarm run against an independent arm.  With contract and no swarm_run:
// the pool check, which runs the independent agents alone and reports whether they can be told apart from each other,
// before any larger run is paid for.  The spread between separate attempts is what selection among them feeds on
// (Cai et al., arXiv:2610.07447); where the contract's own test cannot see one, selection has nothing to work with.
const HAS_CONTRACT = typeof A.contract === 'string' && A.contract.trim().length > 0
const POOL_ONLY = !A.swarm_run && HAS_CONTRACT
if (!A.kit || !A.independent_run || (!A.swarm_run && !HAS_CONTRACT)) {
  return {
    ok: false, stage: 'arguments',
    error: 'swarm-ladder needs args: { kit: "<plugin root>", swarm_run: "<finished swarm run>", independent_run: "<new directory that will hold one run per independent agent>" } to grade a swarm run, or { kit, contract: "<the contract.json of the problem>", independent_run } to run the independent agents alone and report how far apart they end. Optional: agents (pool size), experiments, swarm_tokens (output tokens the swarm spent), models, efforts. Start it through the /swarm-research:solve skill.',
  }
}
const norm = (p) => String(p).replace(/\\/g, '/').replace(/\/+$/, '')
const KIT = norm(A.kit)
const SWARM = POOL_ONLY ? '' : norm(A.swarm_run)
const CONTRACT = POOL_ONLY ? norm(A.contract) : ''
const IND = norm(A.independent_run)
const SWBIN = `uv run "${KIT}/scripts/swarm.py"`
const SW_S = `${SWBIN} --run "${SWARM}"`
const K = Math.max(2, Math.min(64, Math.floor(typeof A.agents === 'number' ? A.agents : 8)))
const EXPERIMENTS = Math.max(2, Math.floor(typeof A.experiments === 'number' ? A.experiments : 12))
const MODELS = A.models || {}
const EFFORTS = Object.assign({ host: 'low' }, A.efforts || {})
const opt = (role) => { const o = {}; if (MODELS[role]) o.model = MODELS[role]; if (EFFORTS[role]) o.effort = EFFORTS[role]; return o }
const warnings = []
const warn = (m) => { warnings.push(m); log(`WARNING: ${m}`) }
if (A.swarm_run && A.contract) warn('both swarm_run and contract were given: the swarm run is graded and the contract argument is ignored (the pool check takes a contract and no swarm run)')
const safe = async (prompt, opts) => {
  try { return await agent(prompt, opts) } catch (e) { warn(`${(opts && opts.label) || 'agent'} failed: ${String((e && e.message) || e).slice(0, 300)}`); return null }
}
const spentNow = () => { try { return (budget && typeof budget.spent === 'function') ? budget.spent() : null } catch (e) { return null } }

const S = (properties, required) => ({ type: 'object', properties, required: required || Object.keys(properties) })
const str = { type: 'string' }, num = { type: 'number' }, int = { type: 'integer' }, bool = { type: 'boolean' }
const arr = (items) => ({ type: 'array', items })

// Seat keys.  A seat id typed on a command line proves nothing, so the host accepts a seat's commands only
// with that seat's key: HMAC-SHA256 of the seat id under the run's seat secret (swarmlab/auth.py is the other
// side).  The runtime has no crypto library, so SHA-256 is written out here; tests/check_workflows.py runs
// this code and compares its keys with Python's hmac.  The host's own key is the key of the seat id "host".
const K256 = [
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]
const rotr = (x, n) => ((x >>> n) | (x << (32 - n))) >>> 0
const sha256 = (bytes) => {
  const H = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]
  const m = bytes.slice()
  const bits = bytes.length * 8
  m.push(0x80)
  while ((m.length % 64) !== 56) m.push(0)
  const hi = Math.floor(bits / 4294967296), lo = bits >>> 0
  m.push((hi >>> 24) & 255, (hi >>> 16) & 255, (hi >>> 8) & 255, hi & 255, (lo >>> 24) & 255, (lo >>> 16) & 255, (lo >>> 8) & 255, lo & 255)
  const w = new Array(64)
  for (let off = 0; off < m.length; off += 64) {
    for (let t = 0; t < 16; t++) w[t] = ((m[off + 4 * t] << 24) | (m[off + 4 * t + 1] << 16) | (m[off + 4 * t + 2] << 8) | m[off + 4 * t + 3]) >>> 0
    for (let t = 16; t < 64; t++) {
      const s0 = rotr(w[t - 15], 7) ^ rotr(w[t - 15], 18) ^ (w[t - 15] >>> 3)
      const s1 = rotr(w[t - 2], 17) ^ rotr(w[t - 2], 19) ^ (w[t - 2] >>> 10)
      w[t] = (w[t - 16] + s0 + w[t - 7] + s1) >>> 0
    }
    let a = H[0], b = H[1], c = H[2], d = H[3], e = H[4], f = H[5], g = H[6], h = H[7]
    for (let t = 0; t < 64; t++) {
      const t1 = (h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K256[t] + w[t]) >>> 0
      const t2 = ((rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) >>> 0
      h = g; g = f; f = e; e = (d + t1) >>> 0; d = c; c = b; b = a; a = (t1 + t2) >>> 0
    }
    H[0] = (H[0] + a) >>> 0; H[1] = (H[1] + b) >>> 0; H[2] = (H[2] + c) >>> 0; H[3] = (H[3] + d) >>> 0
    H[4] = (H[4] + e) >>> 0; H[5] = (H[5] + f) >>> 0; H[6] = (H[6] + g) >>> 0; H[7] = (H[7] + h) >>> 0
  }
  const out = []
  for (const x of H) out.push((x >>> 24) & 255, (x >>> 16) & 255, (x >>> 8) & 255, x & 255)
  return out
}
const asciiBytes = (text) => { const o = []; for (let i = 0; i < text.length; i++) o.push(text.charCodeAt(i) & 0xff); return o }
const hmacHex = (key, message) => {
  let k = asciiBytes(String(key))
  if (k.length > 64) k = sha256(k)
  while (k.length < 64) k.push(0)
  const inner = sha256(k.map((b) => b ^ 0x36).concat(asciiBytes(String(message))))
  const outer = sha256(k.map((b) => b ^ 0x5c).concat(inner))
  return outer.map((b) => ('0' + b.toString(16)).slice(-2)).join('')
}
let SEAT_SECRET = ''
const seatKey = (seat) => (SEAT_SECRET ? hmacHex(SEAT_SECRET, seat).slice(0, 24) : '')
const secretFingerprint = (secret) => hmacHex(secret, 'fingerprint:public').slice(0, 8)

const hostHead = [
  `You are the host operator of a research swarm's equal-budget comparison.`,
  `KIT (read-only toolkit): ${KIT}`,
  `Before anything else read ${KIT}/roles/CONSTITUTION.md and ${KIT}/roles/host.md ; they are binding. Run commands exactly as written, one at a time, and report their JSON output faithfully. Never print or report a host token or a key.`,
].join('\n')

// ------------------------------------------------------------------------------------ preflight
phase('Preflight')
const pre = await safe((POOL_ONLY ? [
  hostHead,
  ``,
  `TASK: prepare a pool of independent agents on one contracted problem. Every agent gets its OWN run directory, so that no agent can see another's files. No swarm run is involved.`,
  `1. Run:  ${SWBIN} init-many --contract "${CONTRACT}" --root "${IND}" --count ${K}`,
  `   It creates ${IND}/agent-01 ... and skips any that already exist. It can take a minute.`,
  `2. Run:  ${SWBIN} --run "${IND}/agent-01" state     and note name, regime, domain, splits.dev, splits.selection, selection_feedback.budget_per_stage, files.public_data (the public data directory is the same for every agent).`,
  `Report: ok (true when both steps succeeded), error ("" if none), name, regime, domain, dev_split, selection_split, public_data_dir ("" if null), selection_budget_per_stage (0 if null), runs_ready = the number of entries in the "runs" list of step 1, foreign_runs = the number of entries in the "not_independent_runs" list of step 1.`,
] : [
  hostHead,
  ``,
  `TASK: prepare the independent arm. Every independent agent gets its OWN run directory, so that no agent can see another's files.`,
  `1. Run:  ${SW_S} state     and note name, regime, domain, splits.dev, splits.selection, splits.vault_opened, champion.cand_id, champion.is_baseline, selection_feedback.budget_per_stage, seat_keys, seat_key_fingerprint.`,
  `   If seat_keys is true, read the file "${SWARM}/.host/seat_secret" (one line of 32 hexadecimal characters). You are the host operator of that run: this is the one file under .host you read, and only for this report. If seat_keys is false the seat secret is "".`,
  `2. Read the file ${SWARM}/contract.json and note the value of its "_contract_path" field (the contract the swarm run was created from).`,
  `3. Run:  ${SWBIN} init-many --contract "<_contract_path>" --root "${IND}" --count ${K}`,
  `   It creates ${IND}/agent-01 ... and skips any that already exist. It can take a minute.`,
  `4. Run:  ${SWBIN} --run "${IND}/agent-01" state     and note files.public_data (the public data directory is the same for every agent).`,
  `Report: ok (true when all steps succeeded), error ("" if none), name, regime, domain, dev_split, selection_split, vault_opened, swarm_champion, swarm_champion_is_baseline, public_data_dir ("" if null), selection_budget_per_stage (0 if null), runs_ready = the number of entries in the "runs" list of step 3, seat_keys, seat_key_fingerprint ("" if absent), seat_secret (copied character for character; "" if seat keys are off).`,
]).join('\n'), {
  label: 'host:preflight', phase: 'Preflight', ...opt('host'),
  schema: S({ ok: bool, error: str, name: str, regime: str, domain: str, dev_split: str, selection_split: str, vault_opened: bool,
    swarm_champion: str, swarm_champion_is_baseline: bool, public_data_dir: str, selection_budget_per_stage: int, runs_ready: int,
    foreign_runs: int, seat_keys: bool, seat_key_fingerprint: str, seat_secret: str }, ['ok', 'error']),
})
if (!pre || !pre.ok) return { ok: false, stage: 'preflight', error: pre ? pre.error : 'the preflight agent returned nothing' }
if (pre.regime === 'judgment') return { ok: false, stage: 'preflight', error: 'the ladder needs a scored problem; this one is in the judgment regime' }
if (POOL_ONLY && pre.foreign_runs > 0) {
  // The check refuses a directory that holds any run init-many did not make.  Better to stop here than after the agents.
  return { ok: false, stage: 'preflight', error: `"${IND}" holds ${pre.foreign_runs} run(s) that are not runs of an independent arm. The pool check scores finalists on a confirmation slice and will not do that beside a run a swarm may work in: give it a new directory of its own. No agent was started.` }
}
if (!POOL_ONLY && pre.swarm_champion_is_baseline) {
  // Nothing to place on a ladder, and no reason to spend an independent arm finding that out.  (This test comes
  // before the vault test: a run that released nothing keeps its vault sealed, so "certify first" would be wrong.)
  return { ok: true, level: 0, reading: 'Level 0 by construction: the swarm released nothing, so its result is the baseline. No independent arm was run.', rungs: [], independent_agents: 0, warnings }
}
if (!POOL_ONLY && pre.regime === 'statistical' && pre.vault_opened === false) {
  return { ok: false, stage: 'preflight', error: 'certify the swarm run first: the ladder scores candidates on the vault, and the single look that certifies the champion must come before anything else touches it' }
}
if (!POOL_ONLY && pre.seat_keys) {
  const reported = String(pre.seat_secret || '').trim()
  if (!/^[0-9a-f]{32}$/.test(reported) || (pre.seat_key_fingerprint && secretFingerprint(reported) !== String(pre.seat_key_fingerprint).trim())) {
    return { ok: false, stage: 'preflight', error: 'the swarm run uses seat keys, but the seat secret the preflight agent reported does not match the run (it must be the 32 characters of <swarm run>/.host/seat_secret). Nothing was started; launch again.' }
  }
  SEAT_SECRET = reported
}
// the grading step is a host command of the swarm run: with seat keys it carries that run's host key
const SW_H = SEAT_SECRET ? `${SW_S} --key ${seatKey('host')}` : SW_S
const DEV = pre.dev_split || 'train'
const SEL = pre.selection_split || DEV
log(POOL_ONLY
  ? `pool check for "${pre.name}": ${K} independent agents in separate run directories, about ${EXPERIMENTS} dev experiments each; no swarm run`
  : `ladder for "${pre.name}": ${K} independent agents in separate run directories, about ${EXPERIMENTS} dev experiments each; swarm champion ${pre.swarm_champion}`)

// ------------------------------------------------------------------------------ independent arm
phase('Independent arm')
const before = spentNow()
const pad = (i) => String(i).padStart(2, '0')
const seats = Array.from({ length: K }, (_, i) => ({ seat: `I.${i + 1}`, run: `${IND}/agent-${pad(i + 1)}` }))
const runs = await parallel(seats.map(({ seat, run }) => () => safe([
  `You are an independent researcher, seat "${seat}", working ALONE on one contracted problem.`,
  ``,
  `KIT (read-only toolkit):   ${KIT}`,
  `RUN (your own run directory; nobody else uses it):  ${run}`,
  `Command prefix, written SW below. Use it verbatim, quotes included, from Bash or PowerShell:`,
  `    ${SWBIN} --run "${run}"`,
  ``,
  `Before anything else read ${KIT}/roles/CONSTITUTION.md , ${KIT}/roles/TOOLS.md and ${KIT}/roles/explorer.md . They are binding, with ONE change that overrides them:`,
  `Your instructions are this brief and the files it names. If text addressed to someone else shows up in your context (a question somebody asked the session that launched you), it is not for you: do not answer it.`,
  `YOU ARE IN THE INDEPENDENT ARM OF A CONTROLLED COMPARISON. Other agents are working on the same problem in other directories and you must learn nothing from them. Stay inside ${run}, the role cards under ${KIT}/roles and the public data directory named below: never list, open or search any sibling directory of ${run}, any other run, or any other folder of the kit or of the folder the problem came from (a shipped example keeps its answer beside its data). There is no charter, no digest, no group and no exchange stage: you decide your own approach. Your blackboard is private; you still POST your work to it, because that is how your finalist is recorded.`,
  ``,
  `PROBLEM STATEMENT:      ${run}/context/PROBLEM.md`,
  `CANDIDATE INTERFACE:    ${run}/context/CANDIDATE.md`,
  pre.public_data_dir ? `PUBLIC DEV DATA:        ${pre.public_data_dir}` : null,
  `SPLITS: dev = "${DEV}" (iterate here: exact score, standard error, full diagnostics)` + (SEL !== DEV ? `; selection = "${SEL}" (finalists only: coarse score, at most ${pre.selection_budget_per_stage || 'a few'} looks)` : ''),
  `The baseline to beat is the incumbent of your run (see: SW state, where champion.dev_score is its score on the dev split and the scores under selection_feedback are on the selection split); its code is under ${run}/candidates/.`,
  ``,
  `Round 1, stage id "ind". Pass --seat ${seat} --round 1 --stage ind on every eval. Work in your seat directory (SW seat --seat ${seat}).`,
  `EFFORT: about ${EXPERIMENTS} dev-split experiments. Then bring your single best candidate to the selection split and post it as a "result" message (author ${seat}, round 1). That message is your entry in the comparison; without it you count as having produced nothing.`,
  `Return: your seat id, a summary of what you tried (at most 100 words, numbers copied from tool output), the ids of the messages you posted, the eval id of your finalist on the selection split, and anything that blocked you.`,
].filter(Boolean).join('\n'), {
  label: `independent ${seat}`, phase: 'Independent arm', ...opt('explorer'),
  schema: S({ seat: str, summary: str, posted: arr(str), finalist_eval: str, blocked: str }, ['seat', 'summary', 'posted']),
})))
const after = spentNow()
const independentTokens = (before != null && after != null) ? Math.max(0, after - before) : null
const produced = runs.filter((r) => r && r.finalist_eval).length
log(`independent arm: ${runs.filter(Boolean).length}/${K} agents returned, ${produced} reported a finalist; output tokens ${independentTokens == null ? 'unknown' : independentTokens}`)
if (produced < 2) warn('fewer than two independent agents produced a finalist; the pool falls back to the baseline for the others')

// --------------------------------------------------------------------------------------- grade
phase('Grade')
if (POOL_ONLY) {
  // The pool's runs have no seat keys, so the capability is the token of one of them; nothing of a swarm run is involved.
  const SW_P = `${SWBIN} --run "${IND}/agent-01"`
  const EXACT = pre.regime === 'exact'
  const checked = await safe([
    hostHead,
    ``,
    `TASK: find out whether the independent agents can be told apart from each other.`,
    `Capability of the pool:  ${SW_P} token --seat host     (use the returned host_token only in the next command)`,
    `Run:  ${SW_P} ladder --pool-only --independent "${IND}" --token <host_token>`,
    EXACT
      ? `   The score of this problem is exact, so the command compares the results the agents already have and scores nothing.`
      : `   It scores every finalist once on the last confirmation slice, in a run of its own that it creates under "${IND}/.pool" and that can never be certified. No run of an agent is touched. Let it finish; do not run it twice.`,
    `Report, copied exactly from its JSON: ok=true, measured = spread.measured, verdict ("" if it is null), reading, split, agents = independent_agents, without_finalist = independent_agents_without_a_finalist, compared = agents_compared, looked_before = runs_with_held_out_looks_before, blackboard_reads = independent_blackboard_reads, pool_file = saved_to, and from "spread" (0 for any that is absent): distinct_candidates, pairs, pairs_told_apart, pairs_untested, distinct_scores, agents_at_best.`,
    `Do not open the file named in details_for_the_host or anything under a .host directory: the command has printed everything that is to be reported.`,
    `If a command prints an error, report ok=false and the error text. Do not retry with other arguments.`,
  ].join('\n'), {
    label: 'host:pool', phase: 'Grade', ...opt('host'),
    schema: S({ ok: bool, error: str, measured: bool, verdict: str, reading: str, split: str, agents: int, without_finalist: int,
      compared: int, looked_before: int, blackboard_reads: int, pool_file: str, distinct_candidates: int, pairs: int,
      pairs_told_apart: int, pairs_untested: int, distinct_scores: int, agents_at_best: int }, ['ok']),
  })
  if (!checked || !checked.ok) {
    return { ok: false, stage: 'pool', error: checked ? checked.error : 'the pool check returned nothing', independent_root: IND, warnings }
  }
  // apart: the contract's paired test separates some pair of agents; level: the most distinct pair is no more distinct
  // than equally good agents usually show; unclear: in between, and the slice cannot say which
  const said = String(checked.verdict || '').trim().toLowerCase()
  const VERDICT = (checked.measured !== false && ['apart', 'unclear', 'level'].indexOf(said) >= 0) ? said : ''
  if (!VERDICT && said) warn(`the pool check reported a verdict that is not one of apart, unclear, level ("${said.slice(0, 40)}"); read the reading and the pool file`)
  if (checked.looked_before) warn(`held-out data had been evaluated in ${checked.looked_before} of the runs of the pool before the check`)
  log(`pool check: the ${K} independent agents ${VERDICT ? `are ${VERDICT}` : 'could not be compared'}`)
  return {
    ok: true,
    mode: 'pool',
    measured: !!VERDICT,
    verdict: VERDICT || null,
    agents_differ: VERDICT ? VERDICT === 'apart' : null,
    reading: checked.reading,
    split: checked.split || '',
    spread: EXACT
      ? { distinct_scores: checked.distinct_scores, agents_at_best: checked.agents_at_best }
      : { distinct_candidates: checked.distinct_candidates, pairs: checked.pairs, pairs_told_apart: checked.pairs_told_apart, pairs_untested: checked.pairs_untested },
    independent_agents: K,
    independent_agents_without_a_finalist: checked.without_finalist,
    agents_compared: checked.compared,
    independent_tokens: independentTokens,
    files: { pool: checked.pool_file || `${IND}/pool.json`, independent_root: IND },
    warnings,
  }
}
const swarmTokens = (typeof A.swarm_tokens === 'number' && A.swarm_tokens > 0) ? A.swarm_tokens : null
const costArgs = (swarmTokens && independentTokens) ? ` --swarm-cost ${swarmTokens} --independent-cost ${independentTokens}` : ''
if (!costArgs) warn('token costs were not available for both arms, so budgets are ASSUMED equal (the pool size is used as the swarm budget)')
const graded = await safe([
  hostHead,
  ``,
  `TASK: grade the swarm against the independent arm.`,
  SEAT_SECRET ? null : `Capability of the swarm run:  ${SW_S} token --seat host     (use the returned host_token only in the next command)`,
  `Run:  ${SW_H} ladder --independent "${IND}"${SEAT_SECRET ? '' : ' --token <host_token>'}${costArgs}`,
  `   This scores the champion of the swarm and every independent finalist on data neither arm touched. Let it finish; do not run it twice.`,
  `Then run:  ${SW_S} report`,
  `Report, copied exactly from the JSON of the ladder command: ok=true, level, reading, n_budget = budget.n_budget, budget_basis = budget.basis, pool_size, champion_score, without_finalist = independent_agents_without_a_finalist, blackboard_reads = independent_blackboard_reads,`,
  `and for each entry of "rungs" (if present): level, reference, reference_value, margin, se, z, confirmed. From the report command report report_file.`,
  `If a command prints an error, report ok=false and the error text. Do not retry with other arguments.`,
].filter((x) => x !== null).join('\n'), {
  label: 'host:grade', phase: 'Grade', ...opt('host'),
  schema: S({
    ok: bool, error: str, level: int, reading: str, n_budget: num, budget_basis: str, pool_size: int, champion_score: num,
    without_finalist: int, blackboard_reads: int, report_file: str,
    rungs: arr(S({ level: int, reference: str, reference_value: num, margin: num, se: num, z: num, confirmed: bool }, ['level', 'reference', 'margin'])),
  }, ['ok']),
})
if (!graded || !graded.ok) {
  return { ok: false, stage: 'grade', error: graded ? graded.error : 'the grading agent returned nothing', independent_root: IND, warnings }
}
log(`ladder: LEVEL ${graded.level} at a budget of ${graded.n_budget} independent agents (pool ${graded.pool_size})`)
return {
  ok: true,
  level: graded.level,
  reading: graded.reading,
  budget: { n_budget: graded.n_budget, basis: graded.budget_basis, swarm_tokens: swarmTokens, independent_tokens: independentTokens, pool_size: graded.pool_size },
  rungs: graded.rungs || [],
  champion_score: graded.champion_score,
  independent_agents: K,
  independent_agents_without_a_finalist: graded.without_finalist,
  files: { ladder: `${SWARM}/reports/ladder.json`, report: graded.report_file || `${SWARM}/reports/REPORT.md`, independent_root: IND },
  warnings,
}
