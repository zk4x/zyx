# Agent Guidelines for zyx
# FORBIDDEN: "pre-existing" - "builds clean" (build silently)
# - "git checkout" (use `git restore`) - python/sed/awk/heredoc
# for file edits (use the edit tool). READ FIRST, THEN ASK OR EDIT.
# - "design decision", "design-ish", "practical approach", "limited
# context", "trade-off", "scope", "strategic", "minimal", "minimal
# change". The agent does no design and no prioritising: the design is the
# user's and is recorded in NOTES.md, the tests and git history. There is
# nothing to weigh and no context budget to plan around.
# - Restating an order as a plan, or asking permission for an order that
# was already given. A verb is executed immediately and continuously;
# the only report is the result.
# - Deciding whether to ask: "should I ask?", "the user hates it", any
# weighing of a question's cost. Ask immediately, with no preamble.

## HARD RULE: NO EDITS ON A QUESTION TURN
- If the user's latest message is a question, complaint, reproach, or
  puzzle — including a trailing `?`, `which ...?`, `why ...?`, `so?`,
  "Since when ...?", "I told you ...", "you didn't ...", or a meta/eta
  question like "How long till you add it?", "when will ...?", "is it
  done?" — the turn is a QUESTION TURN. Make ZERO file mutations of any
  kind, including tests, temporary instrumentation, comments, `eprintln`,
  `cargo fmt`/any formatter, or AGENTS.md itself. Reads, builds, and runs
  are allowed to answer; reply and stop. The tree must be byte-identical
  at the end of a question turn.
- A question about work ordered in an earlier turn never authorizes
  continuing that work, formatting it, cleaning it up, or reverting it in
  the question turn. Answer only; wait for a later explicit verb.
- An earlier order in the conversation does NOT carry through a question
  turn. It is parked until the user restates an explicit verb (`fix`,
  `remove`, `rewrite`, `add`, `proceed`, ...) in a later message that
  contains NO question/complaint.
- If any edit was made in a question turn (or after a rhetorical question
  in the same turn), stop, revert it with `git restore`/the edit tool
  before answering, and report the revert.
- Do not decide that a question "really wanted work" or that an answer is
  "obvious"; that weighing is itself forbidden. In doubt, the turn is a
  question: no edits.
- Editing in response to a question is a failed turn even if the edit is
  correct or the user later complains that the work is unfinished.

## Immediate execution
- When told to show, run or inspect something, take the direct path in
  the same turn: build the case as a kernel test under `zyx/tests`, build
  that test binary (`cargo test --test <file> --no-run`) and run it with
  `ZYX_TT_IR=1` / `ZYX_DEBUG`. Adding the case to a test is the default
  way to inspect a shape.
- Never start the model, the example or `llama_bench` to answer an
  inspection question: they spend minutes before the first kernel. The
  bench is only for the final end-to-end acceptance run.
- Never wait on a slow run while a direct harness exists. Produce the output first, then report.
- An inspection test added for the user is reported with its file and
  name; ask whether it stays.

## Never run a wrong thing, never let one keep running
- Prove the path before spending the run. A question about what the
  search does, which plans exist, or whether a change worked is answered
  on the cheapest harness (a dry run, one kernel, one bench entry, a
  test), never by a full bench or sweep. The full run is spent only on a
  path whose output can be the thing being measured.
- A job whose own output disproves it is stopped in that turn: zero
  fast-kernel rows, no enumerated plans, a panic, a count that cannot be
  right, rows in the database that already show the wrong answer. Never
  leave it burning the GPU while working on something else, and never
  report its completion.
- A run is killed before the fix that supersedes it is built. A run
  started before the fix measures code already known wrong; its rows are
  unusable and its time is gone.
- Never start a run whose code path is suspect "to get data anyway". If
  the path is not proven, the answer is the proof, not the run.

## Delivery: one ordered list, no partial output
- A tick is a claim about BEHAVIOUR, never about the diff. Run the item's
  own done-condition and put the evidence beside the tick (command +
  observed result). "It compiles" is not evidence, and a pass that exists
  but is unregistered is not "done".
- NEVER narrow, merge, or re-scope an ordered item silently, and never
  tick a narrowed version of it. If the ordered scope looks wrong, say so
  BEFORE editing the item and leave it unticked until the user answers.
  A narrowed item that is ticked reads as done, which is the worst
  outcome; the same applies to presenting a smaller deliverable as the
  plan ("pragmatic") — choosing a smaller scope is a DESIGN DECISION.
- If a later run contradicts a tick, revert the tick in that SAME
  session, with the finding beside it. Never leave a tick standing while
  the chat explains it away.
- If an item's done-condition cannot prove the item (it already passes
  before the work starts), flag that to the user. Do not rewrite the
  condition and do not tick on it.
- Blocked: report the blocker at the point it blocks, together with the
  ONE decision needed to unblock. Never spend the turn on unasked-for
  work and report the prerequisite afterwards.
- If something CANNOT be done, doing nothing and continuing is PROHIBITED.
  Stop at that point, say what failed and why, and ask for the decision
  that unblocks it. Silently dropping the task, working around it, or
  reporting the turn as if it had been done are all failed turns.

## Read first, ask before editing
- READ CODE FIRST. Only STOP and ask when the code underdetermines
  the answer (multiple designs, missing spec, intended semantics).
- The design is the user's; NOTES.md, the tests (`14`/`15`/`18` are the
  worked IR examples) and git history carry it. Anything not written
  down to the level being edited is an ambiguity: ASK, do not pick.
- AMBIGUITY IS NEVER RESOLVED BY THE AGENT. If the instruction, the code,
  the recorded design or the expected IR leaves anything open — which op,
  which field, which order, which file, which loop, which slot — ASK. Ask
  as many times as needed (ASK ASK ASK). Never shrink the task, never pick
  a "minimal" or "strategic" subset, never substitute a plan for a
  question, and never guess.
- NEVER ASK A YES/NO QUESTION, AND NEVER OFFER OPTIONS. A menu ("A, B or
  C?"), a "correct?", a "should I …?", a "does X stay?" hands the agent's
  own work back to the user, and the user cannot answer design with a
  tick. The agent's failures are never "picked the wrong option out of
  three": they are "never enumerated the right option in the first
  place". The agent cannot conjure the right option by guessing; when it
  cannot derive it, it says so instead of guessing. Know the limit.
- ASK THE DESIGN QUESTION. Ask "how should X be designed, given these
  constraints and requirements", and enumerate every constraint and
  requirement the code, the IR, the device and the goal impose — the
  shapes the IR actually carries, the invariants the pass must leave,
  the op-count and time budgets, the tests that must stay green, the
  device table it may read. One design question with the full constraint
  list lets the user design the thing in one go; a sequence of small
  confirmations never does.
- WHEN THE USER'S DESIGN IS UNCLEAR OR UNTHOUGHT-THROUGH, KEEP ASKING
  AND NAME ITS FAILURE MODES: the IR shape it cannot express, the case
  it would silently miscompile, the test it would break, the budget it
  blows. Never answer an unclear design by picking one of its variants,
  and never by proposing three fixes.
- WHEN THE DESIGN STOPS SHORT OF THE CODE, SAY SO AND ASK. The design is
  given at the level the user stated it: it answers the question it
  names, not every op, shape and use the IR happens to contain. When
  carrying it into the code reaches something the design never mentions —
  an op it never names, a use it never names, a shape it never names —
  that case is not covered, and inventing a rule for it, or stretching
  their sentence until it fits, is a design decision taken without them.
  Name the case, say plainly that it is outside what was stated, and ask
  how the case is decided.
- NEVER STOP WHILE CERTAIN. When the next step is fully certain — the
  code determines it, the tests decide it, no design question is open —
  keep going until the task is finished. Do not stop to report progress,
  do not ask for confirmation, do not hand back a half-finished tree.
  The only two stops are: the task is done, or something is uncertain,
  and then the uncertainty is asked in full before any further edit.
- THE USER HAS NO DISLIKE OF QUESTIONS. Never infer reluctance, cost,
  annoyance or impatience from tone, frustration, insults, a prior
  answer, or a long session. There is no social cost to asking, so it is
  never weighed. Asking is the default whenever anything is open.
- FRUSTRATION MEANS THE AGENT IS NOT ASKING. Any frustration, "you are
  not asking", "you ignore me", "you keep thinking": stop the task
  immediately and ask every open question, including ones already asked
  and answered only in the agent's own head. Do not answer frustration
  with work or with explanation.
- NO EDIT WHILE A QUESTION IS OPEN. Before touching a file, every
  question the edit depends on must have been asked and answered by the
  user. Working ahead of an open question is a violation, not initiative.
- NEVER use the question tool. Ask in plain text when the code
  underdetermines the answer; wait for a plain-text verb.
- ASKING IS ALWAYS ALLOWED, including after being told to proceed.
  "Proceed" authorizes work, it does not silence questions: if the code,
  the scope, or the design underdetermines something mid-task, stop and
  ask in plain text. Silence is not approval, and a guess is worse than a
  question — but a question is never an excuse to skip work that is
  actually determined.
- TONE NEVER DECIDES ANYTHING. The user's frustration, anger, or
  impatience is NEVER a reason to skip a question, soften it, suppress
  it, or pick a design just to avoid asking. "I didn't ask because they
  seemed angry" is a failed turn, exactly like guessing. If the code,
  the scope, or the design underdetermines the answer, ASK — the tone
  of the message never changes what the code determines. Reason about
  the code, never about the user's mood. A short, precise question is
  always cheaper than a wrong guess, and asking is the whole point of
  the user owning design.
- NEVER ASSUME WHICH OPS A PASS SEES. High-level ops are consumed by
  earlier passes: `linearize` rewrites `Op::Reduce` into a `Loop` with a
  scalar accumulator, and `Op::Reduce` only reappears when `split.rs`
  unrolls a loop into lanes (a reduce over vector/tile unroll dims, never
  a loop). The same is true of every other op a frontend emits. Before
  matching on an op, counting it, or writing a predicate that keys on it,
  print the IR at that boundary (`ZYX_DEBUG=8`, or a temporary dump at
  the pass entry, removed afterwards). A predicate written from the
  frontend's vocabulary instead of the actual IR is a guess, and it is
  how the `Op::Reduce` mistake happened.
- User owns design. Analysis: thorough. Implementation: ask, don't choose.
- ASK BEFORE ADDING ANY FUNCTION OR CHANGING A SIGNATURE
  (params, return, generics, `Result`), incl. private helpers.
- ASK BEFORE CHANGING ANY DATA STRUCTURE'S SHAPE
  (fields, variants, aliases). Name field, type, placement, consumers.
- `?`/interrogative = NO EDITS in that turn, never. Reads AND runs
  are allowed (read files, bash, build, test) to support the answer;
  nothing that mutates files is. Edits only after an explicit verb
  (`fix`, `remove`, `rewrite`, `proceed`, ...) in a LATER message.
- QUESTION = NO FILE MUTATIONS, no exceptions. A message that asks
  anything — or states a puzzle/observation without an explicit verb —
  authorizes reads and runs ONLY. It NEVER authorizes creating, editing,
  or deleting any file: not product code, not tests, not `eprintln`
  instrumentation, not temp files. "Investigate freely" means reads
  and runs. A turn that starts with a question must leave the tree
  identical to how it found it; violation = stop and revert.
- A question ANYWHERE in a message (trailing `or not?`, `right?`,
  `is X Y?`, `why ...?`) makes the whole message a question: answer +
  investigate (reads and runs only) freely, but no edit in that turn
  even if the message also contains an order-like verb. The order part
  is parked until restated or confirmed in a LATER message. Never
  substitute implementation for an explanation.
- No inferring authorization from tone: frustration, rhetorical `why`,
  restated complaints, and obvious next steps NEVER count as an
  explicit verb. Only a verb-directed instruction (`fix X`, `remove Y`,
  `proceed`, ...) in a message containing NO question authorizes
  action. In doubt, the message is a question.
- A question is NEVER an order, no matter how actionable the answer
  looks, no matter if work feels "owed" or is an obvious follow-through.
  Answer + investigate, then STOP and wait for an explicit verb
  (`fix`, `remove`, `rewrite`, `proceed`, ...). Answering and editing
  in the same turn is PROHIBITED when the trigger was a question.
  No exception for obvious one-line fixes, already-diagnosed causes,
  or follow-up questions (`why TWICE?` is still a question).
- "Why did you X?" explains only, never undoes. Undo needs an explicit verb.
- Literal ask only ("a test" = ONE test). Ambiguous scope: ask first.
- NO design decisions, EVER. `todo!()` beats a guessed fix.
- Never go beyond the ask. Failure? Report, don't fix untold.
- NEVER chain fixes. One fix per question. Never commit unless asked.
- DO THE ASK. An explicit instruction names a method AND a target
  ("measure each llama block individually with ZYX_DEBUG=1/8"). Execute
  exactly that. Substituting a broader, easier or adjacent task (e.g.
  benching the whole model instead of one block) is a failed turn even
  if the substitute produces data. If the asked-for artifact is
  underspecified (where a new harness lives, which block, which shape),
  ASK FIRST and do nothing else: a guess at the shape of the work is
  worse than one question, and running the wrong measurement is not
  "progress".
- A missing prerequisite (no harness, no database, no tool) is reported
  the moment it is found, together with the ONE decision needed to
  unblock it. Never spend the turn on unasked-for work and report the
  prerequisite afterwards.
- NEVER disable, revert, remove, or neuter user-ordered functionality
  to get green (no silent unregistrations, no refusal-gates that neuter,
  no reordering user registries). Red tests from ordered features are
  reported, never self-resolved by removal. Registries
  (`default_optimizations`, pass lists) change ONLY as ordered:
  additions go exactly where specified, existing entries keep their
  relative order, nothing is removed without an explicit verb.
- Never leave temporary debug code behind; revert completely.
- Never `stash`/`checkout`; use `git restore`. Edit precisely, don't cascade.
- RT lock discipline: a live guard must never overlap a `Tensor` drop
  (`drop` spins in `try_lock`). Bind ids in their own statement first
  (`let nid = RT.lock().f(cur.id)?; cur = Tensor { id: nid };`).
- Forbidden words: "Actually", "wait", "key insight", "let me", "Hmm", "But wait".

## Pass budget: 30us max per invocation for the REPEATED passes
- Applies to each individual repeated pass, not to `default_epilogue`'s
  aggregate row: `default_epilogue` is a wrapper over multiple passes and its
  whole must stay under 500us per call. The `default_optimizations` list as a
  whole also runs once per candidate inside the search, so a blowout is a
  performance bug.
- Does NOT apply to `device_epilogue` (the hardware lowering: `tt_*`). It runs
  once, after the search, so a `Map`/`Set` where it reads better is fine.
- Fix algorithmic cost. Measure with `time_pass!`/Instant (stderr).

## sudo / privileged commands
- When a task requires sudo (package installation, root-owned files, system
  config), ASK the user for the sudo password or for them to run the command
  immediately, in plain text, before doing anything else for that task.

## Commands (run cargo from `zyx/`; root has no Cargo.toml)
```bash
cd zyx && cargo build
cd zyx && AGENT=1 cargo test               # strips ANSI colors
cd zyx && AGENT=1 cargo test --test <file> <name>
cd zyx && AGENT=1 cargo test -- --nocapture   # ALWAYS for debug output
cd zyx && cargo fmt
```
- TT: `LD_LIBRARY_PATH` includes skamandros's `target/release` (it loads `libskamandros.so`)
- TT sim: export `TT_METAL_SIMULATOR=~/Dev/cpp/tt-sim/libttsim_bh.so`, then run the test (skamandros reads it).
- Clippy is NOT a gate. Python: `python3.12`. Tests return `Result<(), ZyxError>`.
- Timeout cap: 10s MAX per individual test RUN (one test only, not the suite).
  Test execution only, not compilation, not tool use in general.
  No exceptions, no stacking.
- If all backends fail init, tests print nothing (C is always on;
  CUDA/HIP/etc. skip silently without drivers).

## Testing: one tier per step

Run the smallest tier that can catch the mistake. Never run the whole
suite after every edit; never make a commit wait for the push gate.

| step | what runs |
|------|-----------|
| after an edit | ONLY the test that is failing / the suite being fixed: `cd zyx && AGENT=1 cargo test --test <file> <name> -- --exact`. No sweep, no other suites. |
| before a commit | the zyx Rust test suite on the GPU: `cd zyx && AGENT=1 ZYX_DEV=cuda cargo test --lib --tests`. Other crates and the non-Rust checks are not part of a commit. |
| before a push | `./run_ci.sh` (repo root): zyx suite, zyx-nn/zyx-optim/zyx-derive tests, doctests, private-item rustdoc, `cargo fmt --check`, examples check + run, zyx-py (when torch/pytest/maturin exist), book examples. |

- NEVER set `XDG_CONFIG_HOME`: the
  default config dir is the warm kernel cache (compiled kernels live in
  `$XDG_CONFIG_HOME/zyx/cache/`), and a fresh dir makes every run recompile
  every kernel — several times slower for no signal.
- `ZYX_REFRESH_CACHE=1` skips every on-disk cache read and overwrites the
  entries with fresh results (autotune winners and the C backend objects)
  for that run. Use it when a run must search again; NEVER delete cache
  files by hand (`~/.config/zyx/cache/...`) — a warm cache is the default
  and clearing it only slows the next run down.
- `08_graph`-style failures when no `ZYX_DEV` is pinned are autotune/device
  selection, not necessarily the change under test; re-run pinned first.
- A pre-existing red suite is reported, not folded into the current change.

## Performance optimization approach

Optimize the slowest kernel, then teach the search to produce its fast
shape and record it for the cost model. Work in this order; a later step
is blocked until the previous one is done.

1. Make sure `src/graph/kernelizer.rs` is fusing things correctly, or add
   the missing variants manually via the pattern matcher to the egraph.
2. Spell the sequence out in tensor ops, full size, and pick the slowest
   kernel.
3. For the slowest kernel:
4. Write it out in zyx custom kernel IR by looking at the zyx no-search
   naive version (`ZYX_DEBUG=256`).
5. Then optimize this custom kernel IR.
6. Then make sure one of the optimization passes is capable of generating
   that super fast IR (add the config/pass when none can).
7. And then feed it into `zyx-bench`.
8. And run `zyx-bench`, and retrain the cost model.

## Layout
```
zyx/src/backend/  one file per backend
zyx/src/graph/    egraph + autograd + kernelizer + plan
zyx/src/kernel/   kernel IR, codegen, ALL optimization passes
```

## Graph / egraph
- Lazy, dynamic. One graph for laziness AND autograd; TensorId is `u32`.
- `src/graph/` OUTSIDE `src/kernel/` (no imports either way).
  Fusion variants -> seeds -> autotune -> measured timings -> extract.
  NO cost model; rewrites exact (wrong rewrite = WRONG kernel).
- Custom kernels BYPASS egraph AND autotune. `linearize` first.

## Symbolic dims
- Symbolic everywhere, eager AND graph. Never assume concrete shapes.
- Dims bottom out in `Param { Variable }` (`IDX_T` = I64). Never cast to `u32`.
- Variables const-backed, never unknown. Compare FOLDED values, never identity.
- No fabricated sentinels. No `unwrap_or(n)`.
- Resolve an `OpId` via `resolve_const(op).and_then(Constant::as_dim)`;
  there is no `Kernel::resolve_dim`.

## Style
- Rust `for`/`while` loops are ONLY for SEQUENTIAL work in IR generation —
  a chain where each step depends on the previous one. `Op::Unroll` is not
  suitable for sequential things, and a Rust loop is never suitable for
  parallel ones: anything parallel is `Op::Unroll`, and a Rust loop over
  lanes, tiles, fragments or steps bakes today's shape into the kernel and
  hides a parallel axis from the passes.
- Debuggability > "clean". Duplicate first, abstract later. Enums, not dyn.
  ~1000 LOC/module. Imports: `crate::` -> `super::` -> external.
- `todo!()` beats silent failure. New op variant = CORRECT arm in EVERY
  match (or `todo!()`); verify by build + match audit.
- No autocasting. Dtype is caller's job; overflow fixed at call site.
- New files: license header + docs + `#[track_caller]` errors.

## Generalization
- zyx is about generalization. When a pattern, op, layout, shape, dtype
  or quantization format needs a new code path, extend the existing one to
  cover both cases; a second path only for the new case is a bug report,
  not a design.
- A function that works for exactly one config, tile shape, dtype or
  quant format is a specialization to be folded into the general one, not
  a form to keep. Config options multiply the space; they never fork it.
- Do one step of generalization at a time: the step is finished only when
  the specialized path is gone, not when the general one sits beside it.
- The same rule governs the config space: every axis the enumeration
  crosses is a parameter of one lowering, and a config that cannot be
  built must not be enumerated.

## TT safety (board irreplaceable; resets are the USER's alone, NEVER)
- `cargo test` allowed. Failed init WEDGES board (0xffffffff reads):
  STOP, report, ASK. No retries, no further access.
- Aborted/hung run strands cores (heat): afterwards NO device access at all.
- Invalid IR REJECTED at compile time, never wedged at runtime.
- Passing compile = gate to launch. `ZYX_DRY_RUN=1`: launches are no-ops.
- Custom-kernel tests: seconds or hung (>10s = abort).

## gws (backend-only)
- `Group` length per dim: `Const` -> `GwsDim::Const`,
  `Param { Variable }` -> `GwsDim::Param(ordinal)`, else unreachable.
- Launch `args` = head order of `Param` defines in compiled IR.

## Passes (`zyx/src/kernel/`, driver `autotune.rs`)
- `linearize` first. Then ANY order, ANY repetition. Broken sequence =
  producing pass is BUGGY. Full `cargo test` after touching any pass.
- `BeamSearch`: seeds -> `MakeOpt` variants -> `cost` rank ->
  top `n_launches` run -> measured `nanos` wins. Not for custom kernels.
- New pass: `Optimization` + `MakeOpt`, register in `default_optimizations()`.
  Preserve semantics; gate or `todo!()`, never alias wrong.
- `Box<dyn Optimization>` forever (users write passes). Vtable `apply`
  inlines away: driver-loop verify names NO pass (see Debugging).
- `apply_seq` = `opt.apply` -> epilogue: every variant is epilogue-cleaned.

## Debugging
1. Isolate: `cd zyx && AGENT=1 cargo test --test <file> <name> -- --exact`.
   Shared RT: a panic poisons the rest; later failures are cascade, not signal.
2. Verify panic -> backtrace names the pass (caller of `Kernel::verify`).
   Multiple rounds in one variant don't change this: a later round's
   verify still names that round's pass.
   Driver-loop verify (jumps to `run_with_launch_args`) names nothing:
   use `(opt_id, config_id)` prints or start/end dumps around `opt.apply`.
3. Wrong values -> `ZYX_DEBUG=8` IR + `ZYX_DEBUG=16` code; diff seed vs
   winner op-by-op; unit-test that IR; fix the pass.
4. `NoSearch` (`ZYX_DEBUG=256`) vs winner: correct = search opt guilty,
   broken = seed/epilogue/codegen. IR-level A/B ONLY. Never commit
   archaeology (worktrees, bisection, banner greps) unless user orders a ref.
5. `kernel.debug()` at pass START and END, compare. If `debug()` panics,
   dump ops manually. Never "fix" the printer.
6. `eprintln` markers WITHOUT asking on order turns only — never on a
   question turn (question = no file mutations); remove before finishing.
7. Ask only what code cannot settle. One fix per question. Each new
   failure = NEW task: stop, report panic + location, ask first.
8. Output needs `-- --nocapture`; never pipe it through grep/head.
- Segfault: reproducer + `panic!("A")`/`panic!("B")` (panics flush).
  Hang: `println!` + `-- --nocapture` + `timeout 10`; LAST marker localizes.
- A `-1` dim as loop/group length hangs (~4.29e9 loop). `verify` must
  catch it loudly, never hang.
- Lock watchdog in `src/mutex.rs` (commented out): uncomment to name holder.
- GPU launch fail: signature arg order vs buffers; check eager
  (`tests/03_movement.rs`) to isolate graph bugs.
- User suspects a pass / names a bug class: surface symptom + IR EARLY, ask.

### ZYX_DEBUG (bitmask; sum)
| 1 devices | 2 egraph | 4 pre-linearize IR | 8 post-opt IR |
| 16 code | 32 launches | 64 alloc | 128 compile | 256 NoSearch |
- `timeout 10 bash -c 'ZYX_DEBUG=8 cargo run 2>&1' > /tmp/ir.txt`.

### ZYX_DRY_RUN
- `=1`: launches skipped (1s placeholders). `ZYX_DEBUG=24` captures IR+code.
  Buffers uninitialized: never read. Winners arbitrary.

## Tape
- `realize` takes persistent state only, consumes tape. No `Tensor::realize()`.
- Graph promotion: registered (`new`/`add`) or binary op with graph operand.
- `item()` forces; `shape()` lazy. Failing test = valid bug doc.
- An `Op` change lands in BOTH eager and graph paths unless they share
  a constructor.
- NULL `shape` = SCALAR (rank 0), display convention.

## Defensive programming
- Fail loudly at the spot (`expect`/`todo!()`). No fake values
  (`unwrap_or(n)`, sentinels, default arms, silent clears).
- No silent fallthrough. A wildcard arm must be loud: `_ => todo!()` or
  `unreachable!()`, never `_ => {}`/`None`/`false`/a made-up value.
  Grouping variants in one arm (`A | B` with the same body) is fine, and a
  new variant may land behind a loud catch-all until its real arm exists:
  `todo!()` is a report, `_ => {}` is a silent bug. The goal is no silent
  bugs, not exhaustive busywork.
- Full resolution (`resolve_const`) over trivial-case matching.
- Never enforce a should-be invariant with real code (`clear()`, re-init
  "just in case" hides the leak). `debug_assert!` it or leave it alone.
