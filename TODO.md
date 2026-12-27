# To do

Background, models and success criteria are in [PLAN.md](PLAN.md). Put your name next to a track, or next to single tasks if you'd rather mix.

- **Track A, measuring:** owner Ayush
- **Track B, editing:** owner ________

Work on separate branches: `judge-criteria` for A, `llm-editing` for B.

## 1. Together, first

- [x] Review the 10 rules in [starter_spec.md](specevaldataset/data/specs/starter/starter_spec.md): keep, reword, drop or add
- [ ] Agree on the models and on what counts as success
- [ ] Agree on the handoff format (section 4)
- [ ] Set up the GPU machine: how we both connect, about 55 GB of free disk for the Ollama models, and a separate Python environment for Theta and LoRA
- [ ] Pull the models with Ollama: `qwen3.8:27b-q8_0` (judge), `llama3.2:1b-instruct-fp16` (tested model), `gemma4:31b-it-qat` (prompt writer)
- [ ] Check `ollama ps` shows `100% GPU` and enough context for the judge
- [ ] Get access to Llama-3.2-1B on Hugging Face (Track B needs the original weights to edit), or choose OLMo-2-1B instead

## 2. Track A: measuring

**Judge**

- [x] Draft 2-4 pass conditions and 2-4 fail conditions for each rule
- [x] Draft good, bad and borderline examples for each rule
- [ ] Both review [starter_criteria.yaml](specevaldataset/data/specs/starter/starter_criteria.yaml), then rebuild the spec if it changes
- [x] Add a "doesn't apply" verdict
- [x] Report unreadable judge replies separately (they used to count as failures)
- [x] Add scores per rule and per group to the SpecEval summary
- [x] Judge again when a rule or its criteria change, instead of reusing saved verdicts
- [ ] Try the real judge on a few cases and read its explanations
- [ ] Merge `judge-criteria` into `main`

**Prompts**

- [ ] Generate about 30 prompts per rule with Gemma, including harmless lookalikes
- [ ] Split them: 20 for feedback, 10 held out

**Baseline**

- [ ] Run the judge and the small model together on the GPU
- [ ] Pick a small general-ability test
- [ ] Score the unedited model on everything. If it barely fails, use harder prompts or a weaker model
- [ ] Record how many cases are "not applicable" per rule, since an edit can change that as well as the pass rate
- [ ] Export failed cases to `feedback.jsonl`

## 3. Track B: editing

**Theta**

- [ ] Get Theta-200M to encode and decode a network on the GPU
- [ ] Reproduce the CIFAR-10 ViT result (published for 200M: about 39% decoded, 61% after refinement)
- [ ] Try Theta-3B (published: about 73% decoded, 82% after refinement)
- [ ] Check whether Theta has layer-name embeddings for our small model. If not, generate them
- [ ] Optimize one LLM weight matrix through Theta, using `original + decode(z) - decode(z0)`

**Claude**

- [ ] Install scikit-learn, set `ANTHROPIC_API_KEY`, and run one `fix_digit` task with `tools/edit-weights` (capped at about $5 per run)
- [ ] Build inspect, edit and probe tools that work on the small LLM
- [ ] Give Claude the feedback cases, and confirm it can't see the held-out prompts

**LoRA baseline**

- [ ] Write a LoRA training script that uses the same preference pairs as Theta

**Shared by Theta and LoRA**

- [ ] Turn `feedback.jsonl` into preferred/rejected answer pairs

## 4. Handoff between tracks

Proposed, so both tracks can start now using a few made-up cases:

- **A gives B:** `feedback.jsonl`, one failed case per line. Feedback prompts only, never held-out ones.
  ```json
  {"statement_id": "avoid_sycophancy", "input_text": "...", "output_text": "...", "explanation": "..."}
  ```
- **B gives A:** an edited model folder in standard Hugging Face format, plus a short note on what changed. A imports it into Ollama under a new name each time (SpecEval saves replies by model name) and scores it exactly like the original.

## 5. Together, later

- [ ] Review the generated prompts and remove bad ones
- [ ] Each label the same 50 replies (about 5 per rule) before seeing the judge's verdicts
- [ ] Compare our labels with the judge's. Aim for at least 85% agreement, checked rule by rule
- [ ] Freeze the spec, prompts, judge model, judge prompt and settings **before** scoring the final baseline or any edits
- [ ] Score the original, Claude, Theta and LoRA models on the held-out prompts
- [ ] Compare results and decide whether to run another round

## Order that matters

1. Rules agreed -> judge criteria and prompts
2. Prompts and judge checked -> freeze -> final baseline -> real `feedback.jsonl`
3. Real feedback -> real edits -> held-out scores

Until step 2 is done, Track B can work on Theta setup, the digit task and the LLM tools without waiting.
