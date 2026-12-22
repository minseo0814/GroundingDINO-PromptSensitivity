# GroundingDINO · When one word changes the detections

**Project period · April 6 – May 22, 2026** · **Presentation · June 1, 2026**

**Open-vocabulary object detection** · Swin-T OGC · PyTorch · Google Colab T4

On the same street photograph, GroundingDINO returned **six boxes for `car.` and none for `vehicle.`**. This study tracks what changes when a prompt is reworded, including the scores that disappear below the detection cutoff.

![Number of retained boxes for four prompts](docs/assets/wording.svg)

[Notebook](notebooks/groundingdino_prompt_sensitivity.ipynb) · [Score analysis](#score-analysis) · [Threshold sweep](#threshold-sweep) · [Failure cases](#failure-cases) · [Run the experiments](#run-the-experiments)

The study covers nine self-captured photographs and selected COCO examples. The charts redraw recorded results. A box count measures the detector's output. Without matching those boxes to annotations, we cannot infer precision, recall or the number of unique objects.

## Experiment design

The computer vision assignment called for applying a published method to self-captured images in Colab and analyzing failure cases against public examples. This project chose [Grounding DINO (Liu et al., ECCV 2024)](https://arxiv.org/abs/2303.05499) because its categories can be changed through text while keeping the image and weights fixed.

The model extracts visual and text features, exchanges information between them, selects image queries guided by the text, and refines boxes with a cross-modal decoder. The notebook uses pretrained weights without fine-tuning. The two paths below answer different questions. The first shows what a user sees, while the second explains how far the model outputs sit from a decision boundary.

```mermaid
flowchart TD
 A["Local scenes or COCO samples"] --> B["load_image"]
 C["Prompt variants"] --> D["predict"]
 B --> D
 D --> E["Retained boxes and phrases"]
 E --> F["Counts, mean scores and overlays"]
 B --> G["get_query_similarity"]
 C --> G
 G --> H["Per-query maximum token score"]
 H --> I["Histogram and cutoff count"]
 class B,D,F,G,H,I work
 class A,C,E data
 classDef work fill:#CCFBF1,stroke:#087863,color:#104534
 classDef data fill:#DFEBFF,stroke:#375D8D,color:#16304A
```

Teal shows the experiment steps, including calls to the upstream inference library. Blue shows inputs and outputs. The original notebook includes separate tests for lighting, word order, negation, color and local street objects.

| Notebook experiment | Scene | Box cutoff | Text cutoff |
|:---|:---|---:|---:|
| 5 · Category and attributes | 01 | 0.30 | 0.25 |
| 16 · Prompt format | 04 | 0.25 | 0.20 |
| 17 · Threshold sweep | 02 | 0.10–0.50 | 0.20 |
| 18 · Query score histogram | 01 | 0.35 reference | No phrase filtering |

## Score analysis

A zero count hides an important distinction. A candidate can narrowly miss a cutoff or fall far below it. The histogram distinguishes these cases by taking the maximum token score for each of 900 output queries.

```mermaid
flowchart TD
 A["Image tensor"] -->|"1 × 3 × H × W"| C["Swin-T OGC forward pass"]
 B["Normalized caption"] -->|"List of one string"| C
 C -->|"pred_logits · batch × queries × token slots"| D["Sigmoid and select batch index 0"]
 D -->|"900 × token slots"| E["Maximum over token slots"]
 E -->|"900 scores"| F["40-bin histogram"]
 E -->|"900 scores"| G["Count scores above 0.35"]
 class A,B,C data
 class D,E,F,G work
 classDef work fill:#CCFBF1,stroke:#087863,color:#104534
 classDef data fill:#DFEBFF,stroke:#375D8D,color:#16304A
```

In experiment 18, `get_query_similarity` reads the final model output directly. The relevant reduction is:

```python
logits = outputs["pred_logits"].sigmoid()[0].cpu()
max_sims = logits.max(dim=1)[0].numpy()
```

The [recorded histogram](docs/assets/query-text-similarity.jpg) places the highest score for `vehicle.` near **0.18**, below both 0.30 and 0.35. Lowering the cutoff from 0.35 to 0.30 would still leave this prompt empty on that score vector. The public notebook does not capture intermediate encoder activations, so this observation cannot locate a failure inside the encoder.

## Threshold sweep

Experiment 17 held the scene and caption `car. person. traffic sign.` fixed. The loop in experiment 17 calls `predict` at nine box cutoffs while keeping the text threshold at 0.20. Each iteration records the number of boxes and the mean score of those retained.

![Threshold sweep from 0.10 to 0.50](docs/assets/sweep.svg)

```mermaid
flowchart LR
 A["Fixed scene and caption"] --> B["Select next cutoff"]
 B --> C["Run predict"]
 C --> D["Count boxes"]
 C --> E["Mean retained score"]
 D --> F["Plot both curves"]
 E --> F
 class A data
 class B,C,D,E,F work
 classDef work fill:#CCFBF1,stroke:#087863,color:#104534
 classDef data fill:#DFEBFF,stroke:#375D8D,color:#16304A
```

Moving from 0.10 to 0.35 removed **128 of 152 boxes**. Raising the cutoff again to 0.50 removed only 10 more. I would start validation around 0.30–0.35, then measure missed objects and false positives on labeled scenes before selecting an operating point.

[Original sweep and nine-scene comparison](docs/assets/threshold-sensitivity.jpg)

## Failure cases

### Prompt format · Scene 04

| Caption | Boxes | Mean retained score |
|:---|---:|---:|
| `bus. bicycle.` | 2 | 0.768 |
| `bus and bicycle` | 4 | 0.384 |
| `a blue bus on the road` | 1 | 0.873 |

The last prompt requests a single kind of object and adds attributes. It changes the target as well as the phrasing. The highest mean score therefore cannot establish that referring expressions are generally more accurate. [See the original overlays](docs/assets/prompt-format.jpg).

### A false positive in the sky · Scene 06

The sky image returned one `airplane.` box at 0.280 with a box cutoff of 0.25. Experiment 22 maps the normalized box to pixel coordinates for visual inspection. Its score would fall below 0.30, but raising the cutoff could also discard real objects. [Sky and street examples](docs/assets/hallucination-and-local-objects.jpg).

### Different scenes, same caption

| Input for `person. traffic sign.` | Boxes | Mean retained score |
|:---|---:|---:|
| Selected COCO street image | 2 | 0.763 |
| Local scene 02 | 21 | 0.467 |

The mean score differed by **0.296**. Object density, scale and composition also differ between photographs. This pair motivates a matched comparison across many scenes. [Recorded summary](docs/assets/summary-results.jpg).

### Follow-up experiment

Label the target objects in a held-out set of scenes. Compare synonyms that request the same objects, match predicted boxes to annotations at a fixed IoU cutoff, and report precision and recall separately. Sweep thresholds on a development split and freeze the choice before scoring the held-out set. This separates changes in object coverage from changes in the number of duplicate boxes.

## Run the experiments

1. Open the [notebook in Colab](https://colab.research.google.com/github/minseo0814/GroundingDINO-PromptSensitivity/blob/main/notebooks/groundingdino_prompt_sensitivity.ipynb) with a CUDA runtime. Consult [requirements.txt](requirements.txt) and the [upstream model](https://github.com/IDEA-Research/GroundingDINO).
2. The first cells document several setup attempts. Clone the upstream repository under `/content/GroundingDINO`, install the dependencies and download the Swin-T OGC checkpoint to `/content/weights/groundingdino_swint_ogc.pth`. Use the consolidated model loader after restarting the runtime. The earlier loader assumes a different checkout path.
3. Supply your own `/content/scene_01.jpg` through `scene_09.jpg`. For a minimal run, use scene 01 with experiments 5 and 18. Add scene 02 for experiment 17. Select cells by their numbered comments, as some setup numbers repeat.
4. For a new dataset, regenerate the summary from actual predictions. Experiments 14 and 21 contain manually entered historical rows. Running them unchanged will export the old numbers.

## Evidence and scope

- The archived inputs are private and notebook outputs are cleared. Original figures are linked for inspection. The reported values are historical observations, not a fresh GPU run.
- The previous overview listed 0.900 for `white car.` while both notebook summaries list 0.650. Only the consistent count is plotted. The threshold chart is transcribed from the original figure.
- The notebook reports a zero placeholder when no boxes survive. A mean over an empty set is undefined.
- Keep private images and credentials out of version control. Revoke any previously exposed token. See [security guidance](SECURITY.md).

[MIT license](LICENSE) · Upstream models and datasets retain their respective terms.
