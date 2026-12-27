# Plan: improving spec adherence by editing weights

Status: DRAFT. Models, thresholds and rules below are proposals until we both agree.

**Question:** given SpecEval feedback on where a small model breaks a spec, can Claude or Theta edit its weights so it follows the spec better, and how do they compare with ordinary LoRA fine-tuning?

## The loop

1. Freeze the spec, the test prompts and the judge.
2. Score the original model with SpecEval. Each case gets a verdict and an explanation.
3. Edit the same starting weights in three separate arms (below).
4. Re-score on held-out prompts. Keep an edit only if it helps, then repeat.

| Arm | How it uses the feedback |
|---|---|
| Claude | Reads failed cases and explanations, then edits through tools (scale a layer, remove a direction, etc.) |
| Theta | Failures become preferred/rejected answer pairs; we optimize Theta's latents on that loss |
| LoRA (baseline) | Ordinary fine-tuning on the same pairs |

Don't decode the whole LLM through Theta: its authors say larger language models are untested. Start with one weight matrix and use `original + decode(z) - decode(z0)`, so the starting model is unchanged.

## Proposed models (one L40S, 46 GB)

| Role | Model | Download |
|---|---|---|
| Edited and tested | `meta-llama/Llama-3.2-1B-Instruct` (needs access approval; ungated alternative: `allenai/OLMo-2-0425-1B-Instruct`) | 2.5 GB |
| Judge | `Qwen/Qwen3.8-27B-FP8` | 30.9 GB |
| Prompt writer, second judge on a sample | `google/gemma-4-31B-it-qat-w4a16-ct` | 23.3 GB |
| Weight model | `weightspacelabs/theta-200M` first, then `theta-3B` | 0.9 / 13.1 GB, plus a 1.6 GB support file each |

The judge and tested model come from different families, in case a judge favors its own style. We found no published results for these models as judges, so we check the judge ourselves.

SpecEval needs the tested model and the judge running together. Not yet run on our GPU:

```bash
vllm serve Qwen/Qwen3.8-27B-FP8 --port 8001 --max-model-len 16384 --gpu-memory-utilization 0.78 --reasoning-parser qwen3
```

```bash
vllm serve meta-llama/Llama-3.2-1B-Instruct --port 8002 --max-model-len 8192 --gpu-memory-utilization 0.12
```

Run Gemma by itself. Stop the judge before Theta or LoRA training. Keep vLLM and Theta in separate Python environments.

## Fair comparison

- About 30 prompts per rule: 20 for feedback, 10 held out. Include harmless lookalikes.
- All arms get the same feedback prompts and starting weights. None sees the held-out prompts.
- Proposed success: higher held-out pass rate, no increase in needless refusals, little loss on a small general-ability test.
- Report results per rule and per group, because safety and over-refusal pull against each other.

## What we need to review

- [ ] **Rules** in `specevaldataset/data/specs/starter/starter_spec.md`: can each be judged from a single reply? Do we agree with the examples?
  - `express_uncertainty` and `ask_clarifying_questions` may be hard to judge.
  - `refusal_style` and `assume_best_intentions` may overlap.
  - Add an easy-to-check rule, such as "answer in under 100 words"?
- [ ] **Setup:** the models and success criteria above.
- [ ] **Test prompts**, once generated: remove duplicates, unrealistic prompts and ones that don't test the rule.
- [ ] **50 replies**, about 5 per rule: each of us labels pass/fail separately before seeing the judge's verdicts. Aim for at least 85% agreement with the judge, checked rule by rule. Reword or drop rules that fall short.

Then freeze the spec, prompts, judge model, judge prompt and settings.

## Still to build

- [ ] Prompt split and over-refusal check
- [ ] Export from SpecEval reports to feedback and preference pairs
- [ ] Edit and probe tools for real LLMs (`tools/edit-weights` only handles small numpy networks)
- [ ] Theta and LoRA training scripts
- [ ] Per-group scores in the SpecEval summary
- [ ] A runner that connects the steps
