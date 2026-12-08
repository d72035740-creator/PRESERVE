# P2 competitor source reconnaissance

These observations are limited to the pinned files below. No competitor code or assets were incorporated. Before reusing any code or assets, verify the applicable repository and file licenses and preserve required notices. A public repository alone grants no reuse rights. This review does not establish deployment security, benchmark superiority, or statistical calibration.

## 22f3001023/auron

Mapped agent capabilities and CRUD tests establish a bounded operation vocabulary. Use allowlisted grounded intents for engineering questions.

[backend/tests/test_projects_kb_agents.py](https://github.com/22f3001023/auron/blob/b21a3a98cff15cf03ff00459b9ff1fa020b73b8e/backend/tests/test_projects_kb_agents.py) · [backend/app/agents/__init__.py](https://github.com/22f3001023/auron/blob/b21a3a98cff15cf03ff00459b9ff1fa020b73b8e/backend/app/agents/__init__.py) · [backend/app/agents/capabilities.py](https://github.com/22f3001023/auron/blob/b21a3a98cff15cf03ff00459b9ff1fa020b73b8e/backend/app/agents/capabilities.py)

## Anuj-ml/Datum-Kaya-AI-Grand-Challenge

The confidence module combines OCR and VLM agreement, and routes expose typed patch operations. Independent physical proof still needs metric evidence and a separate verifier.

[backend/app/api/__init__.py](https://github.com/Anuj-ml/Datum-Kaya-AI-Grand-Challenge/blob/026f2d43950ba82cad2419dac88ec6fecf0c2523/backend/app/api/__init__.py) · [backend/app/api/routes.py](https://github.com/Anuj-ml/Datum-Kaya-AI-Grand-Challenge/blob/026f2d43950ba82cad2419dac88ec6fecf0c2523/backend/app/api/routes.py) · [backend/app/engine/confidence.py](https://github.com/Anuj-ml/Datum-Kaya-AI-Grand-Challenge/blob/026f2d43950ba82cad2419dac88ec6fecf0c2523/backend/app/engine/confidence.py)

## Itz-Agasta/bankai

The confidence implementation combines agreement, link score, margin, and coverage using a hand-set mean. Preserve heuristic scores separately from calibrated statistics.

[packages/core/src/verify/confidence.ts](https://github.com/Itz-Agasta/bankai/blob/55a1e741b8490164ab50405a328909f9f3dfede9/packages/core/src/verify/confidence.ts) · [apps/cli/test/verify-cli.test.ts](https://github.com/Itz-Agasta/bankai/blob/55a1e741b8490164ab50405a328909f9f3dfede9/apps/cli/test/verify-cli.test.ts) · [apps/mcp/test/verify-tool.test.ts](https://github.com/Itz-Agasta/bankai/blob/55a1e741b8490164ab50405a328909f9f3dfede9/apps/mcp/test/verify-tool.test.ts)

## JoelGeorge2006/Trana-AI

Separate state and decision endpoints feed UI decision actions. Use a read model for historical investigations and an independent review transaction.

[src/app/api/decisions/route.ts](https://github.com/JoelGeorge2006/Trana-AI/blob/cc0b01dfc766c9bfe481fb45ca6594739e7e422f/src/app/api/decisions/route.ts) · [src/app/api/state/route.ts](https://github.com/JoelGeorge2006/Trana-AI/blob/cc0b01dfc766c9bfe481fb45ca6594739e7e422f/src/app/api/state/route.ts) · [src/components/trana/decisions.tsx](https://github.com/JoelGeorge2006/Trana-AI/blob/cc0b01dfc766c9bfe481fb45ca6594739e7e422f/src/components/trana/decisions.tsx)

## SaltyTaro/gatecheck

Verification loads calibration and separates run accounting from the decision. The baseline runner uses project records and tracks citations. Reuse the distinction between observed performance and formal engineering proof.

[src/gatecheck/verify.py](https://github.com/SaltyTaro/gatecheck/blob/618d1828d78c588873e07d87ce4416f2f5dca0c9/src/gatecheck/verify.py) · [src/gatecheck/__init__.py](https://github.com/SaltyTaro/gatecheck/blob/618d1828d78c588873e07d87ce4416f2f5dca0c9/src/gatecheck/__init__.py) · [src/gatecheck/baseline.py](https://github.com/SaltyTaro/gatecheck/blob/618d1828d78c588873e07d87ce4416f2f5dca0c9/src/gatecheck/baseline.py)

## SwaritThakkar/strata-kaya

Decision effects use temporal supersession and explicit contradiction edges. PRESERVE uses immutable evidence revisions and conservative fusion. A future approval audit should link explicit supersession to reviewers.

[strata/api.py](https://github.com/SwaritThakkar/strata-kaya/blob/03032d864824b4c321804de9615f4056fa1310bc/strata/api.py) · [strata/diff/decisions.py](https://github.com/SwaritThakkar/strata-kaya/blob/03032d864824b4c321804de9615f4056fa1310bc/strata/diff/decisions.py) · [strata/extract/models.py](https://github.com/SwaritThakkar/strata-kaya/blob/03032d864824b4c321804de9615f4056fa1310bc/strata/extract/models.py)

## afreenorbit/sightline

Field confidence combines extraction and image-quality signals. A real-photo evaluation harness and HTTP origin policy are separate surfaces. Keep origin checks distinct from tenant authorization.

[sightline/verify/confidence.py](https://github.com/afreenorbit/sightline/blob/7e728b98e06d66421f11583912dc156e0fcb1c75/sightline/verify/confidence.py) · [eval/run_real_photo_decisions.py](https://github.com/afreenorbit/sightline/blob/7e728b98e06d66421f11583912dc156e0fcb1c75/eval/run_real_photo_decisions.py) · [sightline/api.py](https://github.com/afreenorbit/sightline/blob/7e728b98e06d66421f11583912dc156e0fcb1c75/sightline/api.py)

## ambitious-scrap/sitegate

Obligation checks and evidence requests track suspect or inconsistent evidence. Use a structured list of unmet physical constraints and their evidence requirements.

[sitegate/evidence.py](https://github.com/ambitious-scrap/sitegate/blob/006348a6dcdaa71926a504fe1878aca5882cdde8/sitegate/evidence.py) · [sitegate/verify.py](https://github.com/ambitious-scrap/sitegate/blob/006348a6dcdaa71926a504fe1878aca5882cdde8/sitegate/verify.py) · [sitegate/cli.py](https://github.com/ambitious-scrap/sitegate/blob/006348a6dcdaa71926a504fe1878aca5882cdde8/sitegate/cli.py)

## bhavy09112/utellcore

Evidence packs read the ledger and records, expose unknowns, and anchor claims to ledger sequence IDs. A PRESERVE export can bind its schedule and evidence to independently verified trajectory receipts.

[scripts/verify_audio.py](https://github.com/bhavy09112/utellcore/blob/21ae12ad24782e90195329a748b45c48b72666b8/scripts/verify_audio.py) · [siteproof/evidence_pack.py](https://github.com/bhavy09112/utellcore/blob/21ae12ad24782e90195329a748b45c48b72666b8/siteproof/evidence_pack.py) · [tests/test_evidence_bundle.py](https://github.com/bhavy09112/utellcore/blob/21ae12ad24782e90195329a748b45c48b72666b8/tests/test_evidence_bundle.py)

## harshkoli1255/ARGUS

Execution states, allowed transitions, and budget consumption are typed separately from inspection outcomes. Apply that distinction to resumed investigations and terminal engineering verdicts.

[backend/argus/workflows/agent_state.py](https://github.com/harshkoli1255/ARGUS/blob/de9d7a37f47b271ab8a837b05ec809f4611daf3d/backend/argus/workflows/agent_state.py) · [scripts/evaluate_agent.py](https://github.com/harshkoli1255/ARGUS/blob/de9d7a37f47b271ab8a837b05ec809f4611daf3d/scripts/evaluate_agent.py) · [scripts/smoke_test_agent.py](https://github.com/harshkoli1255/ARGUS/blob/de9d7a37f47b271ab8a837b05ec809f4611daf3d/scripts/smoke_test_agent.py)

## priyamraj201-art/amber-site-sense

SQLModel defines project and delivery records, and an evidence service assembles scoped exports. Use project-scoped proof bundles and explicit integrity checks for each exported certificate.

[app/models.py](https://github.com/priyamraj201-art/amber-site-sense/blob/344a3b183ad5bd4be274782b9a6aaa06dbc22ab6/app/models.py) · [app/services/evidence.py](https://github.com/priyamraj201-art/amber-site-sense/blob/344a3b183ad5bd4be274782b9a6aaa06dbc22ab6/app/services/evidence.py) · [app/__init__.py](https://github.com/priyamraj201-art/amber-site-sense/blob/344a3b183ad5bd4be274782b9a6aaa06dbc22ab6/app/__init__.py)

## shubhanshu2103/amber-lens

API tests distinguish review roles and reject invalid transitions. Confidence tests keep missing readings distinct and lower completeness. Use explicit permissions and versioned approval transitions.

[tests/test_api.py](https://github.com/shubhanshu2103/amber-lens/blob/1dd7c55df53a96281ddcd5cb5088889df6f5d75b/tests/test_api.py) · [tests/test_confidence.py](https://github.com/shubhanshu2103/amber-lens/blob/1dd7c55df53a96281ddcd5cb5088889df6f5d75b/tests/test_confidence.py) · [tests/test_gate.py](https://github.com/shubhanshu2103/amber-lens/blob/1dd7c55df53a96281ddcd5cb5088889df6f5d75b/tests/test_gate.py)

## singhgnoor/amber-contextual-intelligence

The verifier-set builder perturbs numbers and citation assignments. End-to-end tests exercise contradiction supersession. Adapt the evaluation idea using independently authored PRESERVE numerical and citation faults.

[RAG-assistant/eval/build_verifier_set.py](https://github.com/singhgnoor/amber-contextual-intelligence/blob/eb03aa1c4e4f24251a6733cf953a1b402bac701e/RAG-assistant/eval/build_verifier_set.py) · [backend/tests/test_api.py](https://github.com/singhgnoor/amber-contextual-intelligence/blob/eb03aa1c4e4f24251a6733cf953a1b402bac701e/backend/tests/test_api.py) · [src/sitemap/api.py](https://github.com/singhgnoor/amber-contextual-intelligence/blob/eb03aa1c4e4f24251a6733cf953a1b402bac701e/src/sitemap/api.py)

