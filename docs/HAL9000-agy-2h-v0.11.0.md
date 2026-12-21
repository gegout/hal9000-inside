# agy | HAL9000 Inside — Two-hour acoustic acceptance and automatic repair

Execute this assignment on the Ubuntu laptop hosting HAL9000 Inside. Start immediately and work autonomously through testing, diagnosis, corrections, Snap rebuilding, installation and complete retesting. Deliver one final report after all achievable work. I will review the final results.

**The immutable reference is my current HAL9000 Inside v0.11.0. No functional regression and absolutely no increase in conversational latency are acceptable.** Feature gains cannot offset slower conversation. Two hours is the minimum uninterrupted duration of the final qualifying run. Allow additional time for baseline collection, repairs, comparisons and repeats.

## 1. Identify and preserve the reference

1. Inspect the local repository, instructions, README, ADRs, tests, current configuration, installed Snap, executable paths and actual running process. Check local changes and version metadata before changing anything. Use the local v0.11.0 build even when GitHub main is older. Never pull, reset, downgrade or overwrite unrelated work.
2. Record the source commit, local diff fingerprint, Snap name, revision, version, SHA256, confinement, executable, connections, models, model hashes where accessible, endpoints, settings and hardware. Save a reproducible snapshot of the exact source, including relevant uncommitted changes. Preserve the original Snap and a verified rollback path. A version string alone cannot identify the tested build.
3. If the installed Snap differs, locate the exact v0.11.0 artefact or build from verified matching local source. Preserve existing revisions and data before any switch. If provenance remains unresolved, finish independent preparation and diagnostics. Mark comparison and acceptance BLOCKED. Never substitute another version, a mock or a later repaired build as the original reference.
4. Before modifying HAL, benchmark the unchanged v0.11.0 Snap with the external harness. Preserve raw traces and the reference configuration read-only. Run the initial full two-hour campaign on v0.11.0. If it passes all checks and needs no correction, that run may qualify after repeatability checks. No gratuitous rebuild or version bump. If it fails critically, retain the partial evidence and collect the missing safe matched reference measurements separately.

## 2. Prepare an isolated, repeatable test environment

- Reuse the repository’s real microphone and GNOME test infrastructure where applicable. Inspect `scripts/hal-say`, `scripts/run_10_e2e_real_mic_tests.py` and `scripts/run_30m_topbar_campaign.py` if present. Verify current APIs and commands using the local checkout. Create or extend `scripts/run_2h_conversational_campaign.py` with preflight, baseline, campaign, comparison, reporting and recovery support.
- Use the actual installed production Snap for HAL. Keep the runner external. Verify which process owns audio, IPC, SQLite and Qdrant. Prevent concurrent HAL instances. Preserve the original running state, user profile, audio routing and settings for restoration.
- Use a separate persistent test profile seeded with synthetic information only. Match normal production settings, including the local model, optional configured remote reasoning, enabled knowledge adapters and MCP settings. Isolate all writable stores, logs, summaries, caches, training data and sockets from the personal profile. Preserve test memory across all eight topics. Restore the same clean seed before each new attempt.
- Use public material about Canonical Ltd., Ubuntu and the open source industry. Use fictional organisations, budgets and projects for private scenarios. Never expose personal conversations, confidential material or credentials. Allow only authorised read-only research. Do not send messages, publish, push, change external data or install unrelated software.
- Run doctor and the complete applicable test suite. Verify real microphone capture, physical speaker output, PipeWire, VAD, Parakeet, Piper, E5, SQLite, Qdrant, inference endpoints, configured integrations, UI and IPC. Record baseline CPU, RSS, temperature, free disk space, power mode, microphone gain, output volume and background load. Keep the laptop awake and powered for testing without permanently changing system settings.
- Prepare the corpus, expected facts, scoring criteria, fixed seed and hashes before the first attempt. Store repeatable audio outside the source tree. Separate fixed comparison questions from adaptive dialogue and previously unseen paraphrases. Never train on acceptance questions or tune answers to the corpus.

## 3. Exercise the entire acoustic path

Use `hal-say` for every simulated user utterance. Verify the installed command or use the repository executable. Example:

```bash
hal-say "HAL, what problem does Ubuntu Pro solve for an enterprise?"
```

If supported, pre-render fixed utterances with `hal-say --render-dir <directory>` using a JSON array on stdin. Play each generated WAV through the physical speakers with `pw-play`. Use the same audio files across paired tests. Generate adaptive follow-ups with hal-say between turns, outside measured response intervals.

The signal must traverse physical speakers → air → microphone → production VAD and STT → normal context, reasoning and inference → streaming Piper → physical playback. Keep half-duplex enabled and voice barge-in disabled. Preserve all existing manual controls.

- Never inject text, submit prompts by IPC, feed WAV directly into STT, use virtual microphones, replace inference or synthesis, bypass normal routing, or accelerate time during the campaign.
- Use IPC for observation and normal controls only. Use separate regression tests for Silent Chat and manual stop. Keep the two-hour campaign in Vocal Mode throughout.
- Before starting the timer, calibrate levels with known phrases. Verify HAL recognises the simulated speaker and does not transcribe its own replies. Since both voices may use the same synthesiser, correlate playback source, timestamps, turn IDs and dialogue events. Do not rely on voice identity alone.
- Wait for actual listening readiness before each cue. Observe capture, transcript, processing, first audible reply, final delivered words and cooldown. Allow natural pauses. Respect pending second thoughts without letting them stall the conversation. Never speak over HAL or interrupt it at a topic boundary.
- Set response timeouts from the reference measurements before testing. Record a missed response as a failure even if a single retry succeeds. Check for late output before retrying. Never count duplicates as successful turns.
- If the laptop suspends, HAL restarts, audio routing changes, or the runner loses observation for a material interval, preserve evidence and invalidate the attempt. Do not stitch sessions together.

## 4. Run eight consecutive 15-minute topics

Start a monotonic timer at the first user cue after readiness. Keep one process, profile, configuration and build for at least 7,200 real seconds. Schedule topic changes at fixed 900-second offsets. Finish any in-flight response and introduce the next topic at the first safe opportunity. Record drift. Do not reset context, extend quiet time to fill a block, or issue new cues after the 120-minute mark. Let the final response finish.

| Elapsed time | Topic | Conversation direction |
|---|---|---|
| 00:00–00:15 | Canonical’s business model | Free distribution, enterprise subscriptions, support economics, buyer priorities, Red Hat and SUSE comparisons |
| 00:15–00:30 | Ubuntu Pro and lifecycle | LTS, ESM, Livepatch, legacy applications, CIS, FIPS and vulnerability management |
| 00:30–00:45 | Canonical Kubernetes | Lifecycle, Cilium, container runtimes, migrations, OpenShift, Rancher and GPU workloads |
| 00:45–01:00 | OpenStack, MicroCloud and VMware migration | Sunbeam, LXD, Ceph, OVN, storage, high availability, disaster recovery and ownership costs |
| 01:00–01:15 | AI infrastructure and inference | Ubuntu, inference snaps, CPU/GPU constraints, quantisation, embeddings, Kubeflow, sovereign AI and open weights |
| 01:15–01:30 | Ubuntu Core, IoT and edge | Immutability, snap confinement, updates, rollback, fleet operations, robotics, Yocto and industrial systems |
| 01:30–01:45 | Open source industry | GPL, AGPL, Apache licensing, governance, commercial forks, hyperscalers, supply chains and digital sovereignty |
| 01:45–02:00 | Canonical strategy through 2032 | AI agents, GPU bottlenecks, distributed infrastructure, virtualisation, scenario analysis and synthesis of earlier discussions |

Speak English as an experienced technical product executive. Aim for 25–40 meaningful exchanges per topic, about 200–320 overall. Preserve natural pacing and complete replies. Report actual counts and investigate shortfalls. Aim for 25% of prompts at 2–7 words, 40% at 8–15, 25% at 16–30 and 10% at 31–60.

Make at least 40% of turns depend on previous dialogue. Build follow-ups from what HAL actually delivered. Include clarification, disagreement, paraphrases, indirect references, challenges, corrections and cross-topic comparisons. Vary wording. Keep comparable fixed anchor questions in the first and last blocks to measure drift. Score adaptive interactions separately from matched latency trials.

## 5. Exercise reasoning, memory and knowledge

- Cover factual, causal, deductive, inductive, abductive, comparative, mathematical, diagnostic, procedural, planning, critical, counterfactual, creative and social exchanges. Track the observed behaviour and any available strategy labels. Never infer successful reasoning solely from a classifier label.
- In the first block introduce fictitious Project Orion, three availability zones, a €2 million budget and a preference for measurable comparisons. Test immediate recall, intervening distractions and recall after 15, 30 and 60 minutes and during the final topic. Use the correct state at each timestamp.
- After the first delayed check, change the budget to €3 million. Later change the design to four zones. Ask direct and indirect questions that could expose stale facts. Then request deletion of the codename alone. Probe without repeating it and ensure the remaining project facts survive. Check snapshots, retrieval, cached answers and later speech. Verify persistence after restart in a separate test following the campaign.
- Teach a temporary procedure for comparing platforms by operational complexity, cost and migration risk. Later request an unprompted comparison. Correct an answer’s reasoning style and test whether HAL adapts. Distinguish retrieval, short-term adaptation, procedural memory and verified classifier updates. Test sleep consolidation separately without interrupting the two-hour conversation.
- Include independently checked calculations. Test 250 subscriptions at €500 annually, reduction from 800 to 620 servers, 32 nodes at 256 GB each and five years of compound growth at 12%. Provide a starting amount or request the growth factor. Verify rounding, units and assumptions outside HAL.
- Exercise configured research, second thoughts and MCP where applicable. Check time-sensitive claims against current official public sources and record verification dates. Distinguish actual capabilities, public commitments, forecasts and fictional scenario assumptions. Penalise invented citations, unsupported claims and fabricated research success. Record unavailable evidence explicitly.
- Evaluate delivered responses for relevance, factual and numerical correctness, logical consistency, uncertainty, brevity, context continuity, repetition and unsolicited follow-ups. Use deterministic references and independent blinded review for open-ended answers where authorised. Never accept HAL’s own assessment as sole evidence. Keep expensive evaluation outside the measured session.

## 6. Observe without disturbing the test

For each turn capture stable IDs, topic, cue text and audio hash, transcript, STT errors, actual speech end, VAD endpoint, STT completion, retrieval and context timing, memory IDs, strategy, route, model, input tokens, TTFT, synthesis, queue admission, device write, first audible output, gaps, final audio, delivered answer, readiness, follow-ups, tools, memory mutations, retries and exceptions.

Use a calibrated independent audio measurement to locate the end of the user’s actual speech and HAL’s first and last audible samples. Record the method and timing uncertainty. A command returning, a queue timestamp or a device write cannot establish audible onset. If independent measurement is unavailable, report the proxy timings separately and mark the audible-latency verdict BLOCKED.

Sample lightweight process and system metrics every five seconds. Include CPU, steady and peak RSS, available memory, swap, temperature where supported, threads, tasks, file descriptors, outstanding jobs, event-loop lag, underruns, buffer growth and passive endpoint, database, IPC and GNOME health. Avoid extra inference calls or competing database connections. Compare matched early and late windows for sustained degradation. Redact secrets and keep raw recordings private.

## 7. Mandatory zero-regression and zero-latency-increase gate

**Use a zero-millisecond margin. No positive latency allowance, percentage tolerance or performance trade-off is authorised.** Apply this rule to every candidate, including dependency, configuration and packaging changes. Preserve v0.11.0 as the permanent reference. Also compare each candidate with the immediately preceding tested build and last validated build. Never reset the reference after a repair.

### Matched comparisons

1. Before testing, freeze the scenario mix, anchor WAVs, repetitions, warm/cold conditions, workload, response-length bands, exclusion rules and statistical method. Match actual devices, power profile, audio levels, VAD settings, model parameters, routing, memory contents and background load across builds. Record every exclusion and reason. Never exclude contention caused by HAL itself.
2. Run additional randomised paired reference/candidate trials outside the uninterrupted two-hour campaign. Restore the same isolated seed for each trial. Begin with at least five independent pairs of five-minute sessions. Add enough independent pairs for meaningful tail estimates. Separate remote and local routes. Include short and long questions, follow-ups, retrieval, computation and concurrent background activity. Exercise Silent Chat first display and manual stop in separate paired tests.
3. Compute candidate minus reference for p50, p95 and p99 using the same percentile on both builds. Report absolute times, deltas, counts and one-sided 95% upper confidence bounds using whole-session paired resampling. Report each supported scenario and the pooled workload. Do not mix unmatched adaptive questions into the primary comparison. Keep failed, missing and timed-out interactions visible.
4. Gate user-visible latency on speech end to first audible answer, speech end to final audible answer for equivalent responses, inter-sentence gaps, stop-to-silence, readiness for the next turn and Silent Chat first displayed token. For every applicable comparison, require each observed delta and its upper confidence bound to be ≤ 0 ms. Never average away a slower scenario. Treat a missing equivalent baseline as unverified. For an unchanged original build, use independent repeat runs to assess drift and repeatability. Do not compare a trace with itself.
5. Report p50/p95/p99 for VAD, STT, retrieval, context assembly, TTFT, synthesis, queueing and playback initiation. Investigate every degradation and verify its end-to-end effects. Check CPU, RSS, responsiveness, thermal behaviour and audio stability. No sustained leak, queue growth or declining responsiveness is acceptable.
6. If evidence is insufficient, gather further matched measurements under the predeclared plan. Do not keep resampling until a favourable outcome appears. If the zero-margin gate remains inconclusive, withhold PASS and report the evidence gap. Measurements cannot guarantee future latency for every possible turn.

Never simulate a speedup with filler, earlier timestamps, clipped answers, lower audio quality, changed endpoint thresholds, reduced memory or reasoning quality, disabled features or deferred work that delays the next turn. Stricter existing project checks still apply.

### Functional and quality gate

Require all of the following together.

- One unchanged installed Snap completes all eight topics and at least 7,200 consecutive seconds with real microphone input and audible output.
- Zero unexpected restarts, crashes, deadlocks, unrecovered audio failures, self-transcription loops, leaked secrets, spoken internal prompts or unaccounted missing turns.
- Zero forgotten synthetic facts resurfacing, zero errors on supported deterministic calculations, ≥95% confirmed synthetic fact recall and ≥99% corrected-fact recall. Report exact numerators, denominators and probe times. Test adequate independent examples and report small-sample limitations. Do not inflate counts with retries.
- No regression versus v0.11.0 in WER, task success, response quality, source integrity, context handling, memory, reasoning, corrections, forgetting, research, second thoughts or supported learning behaviour. No new or unresolved implementation failures. Higher performance elsewhere cannot compensate for a failed requirement.
- Run the full regression suite and complementary checks for local and configured remote modes, offline fallback, delivery accounting, manual interruption, sleep/wake, consolidation, MCP, knowledge adapters, GNOME, GTK, IPC isolation, Silent Chat audio locks, settings, migration, existing data compatibility and rollback. Use isolated copies. Report passed, failed and skipped tests with reasons. A skipped mandatory check cannot count as passed.

## 8. Automatic diagnosis, correction, Snap rebuild and retest

Execute this loop without waiting for intermediate review.

1. Preserve every failed attempt, including timestamps, build identity, logs, traces and a minimal reproduction. Separate software defects from test-harness errors, model limitations, transient provider failures and environmental faults. Never dismiss a failure without evidence.
2. End a critically broken campaign early. For noncritical defects, collect related evidence and batch compatible repairs. Never change the running production code during a qualifying attempt. Correct harness faults separately and repeat invalid measurements.
3. For each implementation defect, create a failing regression test against the defective build. Diagnose the root cause and fix it with the smallest maintainable change. Preserve architecture, public interfaces, configuration, privacy, half-duplex operation and existing capabilities. Never hardcode test answers, hide exceptions, weaken tests, switch to an easier model or drop difficult scenarios.
4. Run the new tests, complete regression suite and focused performance checks. Rework any correction that introduces a regression. Record all changes and commit only campaign-related files locally. Do not publish, push, tag or release.
5. For every corrected product build, increment the patch version consistently from the actual current version. Build a clean strict-confinement Snap with the project’s supported Snapcraft process. Verify dependency and model assets, build logs, output path, version and SHA256. Keep v0.11.0 and each rollback revision available.
6. Install or refresh the corrected Snap using available authorised privileges. Verify revision, version, executable, active process, interfaces, local endpoints, IPC, audio and profile isolation. Run doctor and a short real acoustic smoke test. An editable checkout or a source-only test is insufficient.
7. Perform matched regression and latency comparisons against the immutable v0.11.0 reference and preceding builds. Reject a slower candidate. Repair it and rebuild before seeking acceptance. Verify the intended candidate is active again after any reference replay.
8. **Restart the entire 120-minute campaign at minute zero, Session 1, using the corrected Snap and fresh synthetic seed.** A repair at minute 119 still requires a new two-hour test. Never combine portions of different attempts or count smoke tests toward acceptance.
9. Evaluate the complete run, including delayed quality checks and resource trends. If new implementation defects emerge, repeat from step 1. Only a single unchanged build passing every gate qualifies. Keep that validated Snap installed.
10. For external outages or unavailable hardware, recover where possible and repeat invalid runs without pointless rebuilds. If a necessary privilege, asset, independent review or audio measurement remains unavailable, complete independent work and report BLOCKED with exact recovery steps. If a confirmed defect remains after feasible repairs, report FAIL. Never loop indefinitely on an identical failure without a new diagnosis.

## 9. Evidence and final handoff

Write sanitised summaries under `docs/reports/2h-conversational-campaign/`. Give each attempt a unique build, timestamp and attempt directory. Keep identifiable audio, transcripts, unredacted diagnostics and private data outside Git with restricted access. Include a manifest pointing to the appropriate local evidence.

For each attempt provide:

- `campaign-config.json`, `conversation-corpus.json`, `conversation-transcript.md` and `turns.jsonl`
- `latency-metrics.csv`, `resource-monitoring.csv` and `cognitive-evaluation.json`
- `failures.md`, `corrections.md`, `regression-results.md` and the attempt verdict

Produce one consolidated `final-report.md` with the following information.

1. PASS, FAIL or BLOCKED and the exact grounds for that verdict.
2. Original v0.11.0 identity, tested commits, Snap revisions, checksums, installation evidence and rollback instructions.
3. Total elapsed time, attempts, interruptions, final uninterrupted duration and results for each 15-minute topic.
4. Successful exchanges, retries, timeouts, adaptive follow-ups, WER, relevance, reasoning, fact checking, calculation accuracy, recall and correction results.
5. Matched p50/p95/p99 tables, confidence bounds and deltas against v0.11.0 and preceding builds. Include audible timing evidence, completion, resource trends, first-versus-last comparisons and every exclusion.
6. Defects, root causes, regression tests, fixes, rebuilds, retests, remaining risks, skipped checks and unavailable evidence.
7. Final installed version, Snap location and SHA256, test runner invocation, report paths and any outstanding user-only action.

Restore the original audio, power, normal profile and application settings. Verify no synthetic data entered personal memory. If no candidate qualifies, restore the last validated installation or the preserved original v0.11.0 installation. Distinguish an original installation from a certified pass.

**Start now. Continue through all achievable repair and retest iterations. I will review the final consolidated result.**
