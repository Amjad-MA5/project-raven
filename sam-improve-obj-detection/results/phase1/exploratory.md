# Exploratory prompts · broken white line

Date: 2026-11-29 UTC. These are prompt sanity checks on the three labelled chips, not validation metrics. In text-plus-box and box-only runs, the same annotated object was supplied as a positive exemplar, so overlap on it is a free hit. The areas are not exhaustively labelled; candidate masks outside the three boxes cannot be counted as false positives or true positives.

Text prompt: `dashed white road marking`. One positive box was supplied in each box-only or text-plus-box chip. Level 1 is native resolution. All candidates above the 0.05 model floor were retained up to 100 per chip.

| Annotation ID prefix | Text-only best IoU | Box-only best IoU | Text + box best IoU |
| --- | ---: | ---: | ---: |
| `06d24254` | 0.318 | 0.415 | 0.394 |
| `ae2e4732` | 0.474 | 0.600 | 0.566 |
| `8e099a4a` | 0.467 | 0.594 | 0.661 |

The maximum-overlap candidate scores were respectively 0.059/0.919/0.922, 0.097/0.912/0.904 and 0.778/0.117/0.910. A positive box raised the target score for two boxes; for the third, text-plus-box performed better than box-only. This supports continuing with text-plus-box experiments after exhaustive validation regions exist, but it does not establish a production configuration.

The raw proposals contain obvious look-alikes: road edges, vehicle surfaces and other bright objects. A size filter based on the observed mark dimensions (about 3.49–4.88 m long and 0.60 m wide) reduced a 252-mask text-plus-box sample to 17 candidates at score ≥ 0.5, but the labels cannot show whether those 17 are correct. Those bounds are only an exploratory setting.

Per-chip raw masks and previews are local under `results/phase1/exploration-*` and ignored by Git. The code and commands to reproduce them are in the adjacent `sam_improve/` package and the main README.
