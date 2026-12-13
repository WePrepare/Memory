# M04 · Skill Graph and MNEMOS Memory

Part of the [AI Interviewer](https://github.com/WePrepare) platform. This repo holds one module and runs on its own. M04 is the root of the dependency graph: eighteen modules read it and it reads none of them.

Built on one rule: if we can't show the answer that moved a number, the number doesn't move.

It holds a concept graph (what there is to know and what depends on what) and, per student, a belief about what they know. That belief is a posterior with uncertainty that decays, not a score. Every module reads it before acting and writes evidence-linked observations after. It is why the HR round knows what the technical round found, and why a second session can open with "last time you broke on how indexes work." Students never see the words "skill graph". They see an interviewer that remembers them.

| | |
|---|---|
| Port | API 8104 ([PORTS.txt](PORTS.txt)) |
| API docs | http://127.0.0.1:8104/docs |
| Upstream health | http://127.0.0.1:8104/v1/deps |
| Spec | `plan_in_depth/M04_Skill_Graph_Memory.md` |

## Run

```bat
start_graph.bat
```

This opens one Windows Terminal window with a tab per service. The last tab is the control tab: **Y** closes exactly what was opened, **N** leaves it running. Shutdown is by PID, never by window title. `start_all.bat` also starts any sibling module repo on disk.

If the API has nothing to say, seed a demo student with `python seed.py` in `Backend`. It goes through `record()` for every observation, so the evidence drawer works on the demo.

## What the seed shows

```
Recursion              weak         needs work      p=0.21  n=2
Hashing                adequate     solid           p=0.63  n=2
Arrays                 emerging     just started    p=null  n=2  prop=4
Control Flow           not_tested   not tested yet  p=null  n=0  prop=6
not yet tested: 112 of 120
```

- **`p=null`, never `0`.** A student never asked about graphs didn't score zero on graphs.
- **Arrays is `emerging` after two correct answers.** Both were top-rubric answers on easy items. A top category is a censored observation ("at least this good"), so the standard error stays wide until M05 asks something harder.
- **Control Flow is `not_tested` with `prop=6`.** Six answers implied something about it but nobody asked directly, so inherited evidence alone renders as not tested. The inherited estimate still exists and M05's selector uses it.
- **112 of 120 collapse to a count**, because an empty grid teaches a student the product is broken.

## What the other modules read

| Building | Call | Auth |
|---|---|---|
| M01 resume, M02 JD, M03 GitHub | `GET /v1/concepts`, `POST /v1/concepts/resolve` | public |
| M02 gap analysis, M15 preparation | `GET /v1/candidates/{id}/mastery`, `GET /v1/skill-graph/theta?candidate=&concepts=` | self, service |
| M05 CAT bootstrap | `GET /v1/skill-graph/theta` at session start, then hold your own provisional theta | service |
| M06 interviewer context | `GET /v1/candidates/{id}/profile-summary?session_id=` | service |
| M13 evaluation results | `POST /v1/candidates/{id}/observations` (a list, one transaction) | service |
| M16 counselor | `GET /bottlenecks`, `/retests`, `/trajectory` | self |
| M19 reports | `GET /trajectory`, `/export` | self |

Four rules that save a bug each:

1. **Resolve labels, never hardcode concept ids.** `POST /v1/concepts/resolve` handles aliases and says what it couldn't resolve.
2. **Consume `mastery_p`, not `theta`.** `theta` is a logit on [-4, 4] where 0.0 is exactly average. M15 once shipped `1 - theta` and it was wrong over most of the range.
3. **A missing key means "not measured".** Never default it to 0.
4. **Send `ai_core.service.headers()` on every service call.** Service endpoints are never open. Across machines, set `SERVICE_SECRET` to one value everywhere.

`profile-summary` ships `recent_sessions` and `facts` empty on purpose. They fill in when M6 lands, and an empty list is a promise where a missing key would be a migration.

The student's picture lives at `/v1/candidates/{id}/photo` (set from Settings, JPEG or PNG, cropped square by the browser). The export returns it and the delete removes it.

## The rules this module keeps

1. **Every number traces to something the student said or did.** There is one write path, `record()`. An observation without a resolvable evidence reference is rejected by the type system, and the mutation helper refuses to run outside that path at runtime.
2. **"Not tested" is not zero.** Five states, one published definition in `ai_core.mastery`.
3. **Decay widens the error bar and never lowers the estimate.** A student must never appear to get worse by doing nothing, and a bar never vanishes once shown.
4. **Evidence of competence transfers. Evidence of failure doesn't.** A correct DP answer weakly raises recursion. A wrong one widens its descendants' uncertainty instead of lowering them, so the selector goes and checks.

## Layout

```
plan_in_depth/M04_Skill_Graph_Memory.md    the spec
packages/knowledge/ontology/concepts.yaml  120 hand-curated concepts
module.json                                dependencies (none)

Backend/backend_M04_Skill_Graph_Memory/
  app.py          runs this module on :8104
  router.py       API surface: public, service, self
  models.py       data contracts, one schema for both stores
  ontology.py     loading, linting, graph walks
  store.py        the write path (everything else reads)
  estimators.py   IRT (2PL, GRM, 3PL) and BKT, pure arithmetic
  propagation.py  the asymmetry and its clamps
  service.py      read paths, bottleneck, re-test queue, working tier, export and delete
  keys.py         credentials and the service secret
  simulation.py   the mis-specification grid
  priors.py       the cohort prior
  jobs/           offline runners: simulate.py, decay.py (nightly sweep)
  tests/          117 tests, 15 release gates
Backend/seed.py   a demo student, through the real write path
```

`estimators.py`, `propagation.py` and `ontology.py` are pure logic over in-memory values, so the arithmetic tests without a database.

## Shared code

`ai-core` comes from [Platform_Core](https://github.com/WePrepare/Platform_Core), pinned by tag (v0.11.0). It carries contracts that more than one module speaks:

| | |
|---|---|
| `ai_core.evidence` | `EvidenceRef` and its resolution. M13 produces them, M04 stores them, M19 projects over them and M16 renders them |
| `ai_core.mastery` | The five states, `mastery_p`, decay and hysteresis, rendered by M04, M05, M15, M16 and M19 |
| `ai_core.guard` | The guard on every route, which reads a student named in the query as well as the path |

To work on both repos at once, install the local checkout over the pin with `pip install -e ..\..\Platform_Core\python` and then `pip install -e . --no-deps`. Don't relax the pin in `pyproject.toml` to make the loop faster.

## Test

```bat
cd Backend
python -m pytest -q
python -m pytest -m gate -q
```

Everything runs offline against an in-memory database. The gates encode the contract with the other modules, and any failure is a P0:

| Gate | Asserts |
|---|---|
| AC-4.1, 4.1b | Every mastery change, including propagated ones, traces to a resolvable evidence ref. No mastery row exists without an observation |
| AC-4.2 | `not_tested` is never rendered as a number or returned as `0.0` |
| AC-4.3 | No mastery is written outside `record()`, by local grep and runtime guard |
| AC-4.10 | `FailureSignature` is unreachable from any endpoint, and every candidate route identifies its caller |
| AC-4.11 | No observation is written without an active consent record |
| AC-4.13 | `profile-summary` is byte-identical across 10 calls with `record()` interleaved |
| 6.1 | The shipped ontology lints clean |
| 6.8 | The bottleneck query returns what the card renders, and nothing for a student with no measurements |

## Not built yet

Against the build order, M0 to M5 are done.

- **M6, memory tiers.** Distillation behind the four screens, hybrid retrieval and a 150-query eval set. This fills `facts` and `recent_sessions` and is needed for `GET /memory/search` and `GET /facts`. AC-4.8 wants nDCG@5 of at least 0.75 and better than vector-only, which can be missed.
- **M7, surfaces.** The mastery map, "what I remember about you" and the Streamlit ops app. This repo has no `Frontend/` yet, and no other module is blocked by that.

Two non-code items are on the critical path: the faculty walk of the prerequisite edges (AC-4.9, which gates Phase-1 exit) and the ethics annexe. The ontology ships `reviewed: false` and every endpoint serving it says so.

If a behaviour isn't in the spec, change the spec first.
