# GroundingDINO · When one word changes the detections

**Project period · April 6 – May 22, 2026** · **Presentation · June 1, 2026**

**Open-vocabulary object detection** · Swin-T OGC · PyTorch · Google Colab T4

**One prompt, two streets.** With `bus. person.`, Grounding DINO returned twelve boxes in the London example and one in Seoul. In the second photo, the bus occupies a small part of the frame behind the bicycle. The single retained box scored higher than the London average.

[![Published experiment figure showing a close London bus and a distant bus on a Seoul street](docs/assets/bus-scenes.jpg)](docs/assets/bus-scenes.jpg)

| Scene | Retained boxes | Mean score |
|:---|---:|---:|
| London · COCO val2017 | 12 | 0.559 |
| Seoul · self-captured | 1 | 0.806 |

Changing the scene changes the objects, their scale and the background. To isolate the effect of wording, I held the photograph fixed in the next experiment.

[Notebook](notebooks/groundingdino_prompt_sensitivity.ipynb) · [Score analysis](#score-analysis) · [Threshold sweep](#threshold-sweep) · [Failure cases](#failure-cases) · [Run the experiments](#run-the-experiments)

The study covers nine self-captured photographs and three selected COCO val2017 examples. The charts redraw recorded results. A box count measures the detector's output. Without matching those boxes to annotations, we cannot infer precision, recall or the number of unique objects.

## Same street, four prompts

[![Four outputs from the same photograph of a bus and bicycle](docs/assets/bus-prompts.jpg)](docs/assets/bus-prompts.jpg)

| Left to right | Prompt | Boxes | Mean score |
|:---|:---|---:|---:|
| 1 | `bus. bicycle.` | 2 | 0.768 |
| 2 | `bus and bicycle` | 4 | 0.384 |
| 3 | `a blue bus on the road` | 1 | 0.873 |
| 4 | `a green bicycle parked on the sidewalk` | 1 | 0.923 |

Switching from periods to “and” doubled the box count and halved the mean score. The final two prompts each ask for only one object type. Their higher scores cannot establish better coverage. Select any photo panel to inspect the original figure at full resolution.

## Experiment design

On the same street photograph, GroundingDINO returned **six boxes for `car.` and none for `vehicle.`**. This study tracks what changes when a prompt is reworded, including the scores that disappear below the detection cutoff.

![Number of retained boxes for four prompts](docs/assets/wording.svg)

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
| 28 · Word order | 02 (shown pair) | 0.30 | 0.25 |
| 29 · Negation | 01 (parking) | 0.25 | 0.20 |
| 30 · Color attributes | 01 | 0.25 | 0.20 |
| 31 · Cross-image check | 01–09 | 0.30 | 0.25 |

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

**Why does the histogram show five cars?** Slide 5 shows six boxes for `car.` at the experiment 5 cutoff of 0.30. Slide 6 counts five scores above 0.35 in experiment 18. These are separate measurements. The saved figures do not identify the sixth candidate across runs.

The report describes a hook at the encoder. Neither notebook contains that hook. Text-guided selection precedes the six decoder layers, whereas the code above reads predictions after decoding. The histogram cannot tell us which layer caused a low score.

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

The retained mean rose from **0.227 at 0.10** to **0.541 at 0.35** as lower scores were filtered out. Moving from 0.10 to 0.35 removed **128 of 152 boxes**. Raising the cutoff again to 0.50 removed only 10 more. I would start validation around 0.30–0.35, then measure missed objects and false positives on labeled scenes before selecting an operating point.

[Original sweep and nine-scene comparison](docs/assets/threshold-sensitivity.jpg)

## Failure cases

### Does the model respect the words that qualify a category?

| Test · slide 8 | First caption · boxes / mean | Second caption · boxes / mean |
|:---|:---|:---|
| Order · intersection | `car. person.` · 20 / 0.491 | `person. car.` · 20 / 0.491 |
| Negation · parking lot | `car.` · 6 / 0.550 | `no car.` · 5 / 0.392 |

Both orders returned 11 person and 9 car labels. Matching totals leave open whether the individual coordinates matched. Adding “no” reduced the mean by 0.158 but still returned five boxes. For an application that needs to flag an empty parking area, I would detect cars first and evaluate occupancy inside the region separately.

### Color as a negative control · Scene 01

Slide 9 includes the full table from experiment 30. The last two colors were absent according to the scene review.

| Caption | Boxes | Mean score |
|:---|---:|---:|
| `car.` | 6 | 0.5498 |
| `white car.` | 1 | 0.8997 |
| `black car.` | 1 | 0.6705 |
| `silver car.` | 3 | 0.4736 |
| **`red car.`** | **4** | **0.4568** |
| **`blue car.`** | **4** | **0.4645** |

The white-car result alone looks convincing. The absent colors expose a second question. Can the detector reject a plausible object when the requested attribute is missing? A useful next test is to match each returned box to a car with a verified color and count attribute errors separately from localization errors.

### A false positive in the sky · Scene 06

[![Sky photograph with zero car, person and cat boxes and one false airplane detection](docs/assets/sky-prompts.jpg)](docs/assets/sky-prompts.jpg)

**Read from left to right.** The first three prompts (`car.`, `person.`, `cat.`) returned zero boxes. In the last panel, look for the small red mark beside the diagonal wire above the building. The frame contains no airplane.

Experiment 22 converts normalized centers and dimensions to pixels. The report places an `airplane.` box where a wire meets a building corner. Masking that area and an unrelated control area would help test the geometric explanation. The report gives **0.345** (p. 2) and the manual summary **0.280**. Both clear 0.25. Only the first clears 0.30, so the evidence cannot establish that 0.30 fixes this error. [Sky and street examples](docs/assets/hallucination-and-local-objects.jpg).

### Different scenes, same caption

![Two scene pairs with opposite changes in mean retained score](docs/assets/pairs.svg)

| Caption | COCO · boxes / mean | Seoul · boxes / mean | Seoul minus COCO |
|:---|---:|---:|---:|
| `person. traffic sign.` | 2 / 0.763 | 21 / 0.467 | **−0.296** |
| `bus. person.` | 12 / 0.559 | 1 / 0.806 | **+0.247** |

The first row uses the notebook spelling of the abbreviated caption in Table 1. The second comes from the London and Seoul overlays on slide 11. The direction reverses, and the higher Seoul mean in the second pair represents just one box. Differences in scale, crowding and composition prevent a regional conclusion. [Recorded summary](docs/assets/summary-results.jpg).

**One caption across nine photos.** With `car.` fixed, experiment 31 returned the following counts (slide 12). An empty output can be appropriate in a sky or stairwell image. Annotations would be needed to count misses.

| Scene | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Boxes | 6 | 13 | 9 | 10 | 3 | 0 | 1 | 0 | 0 |

### Follow-up experiment

Label the target objects in a held-out set of scenes. Compare synonyms that request the same objects, match predicted boxes to annotations at a fixed IoU cutoff, and report precision and recall separately. Sweep thresholds on a development split and freeze the choice before scoring the held-out set. This separates changes in object coverage from changes in the number of duplicate boxes.

## Run the experiments

1. Open the [notebook in Colab](https://colab.research.google.com/github/minseo0814/GroundingDINO-PromptSensitivity/blob/main/notebooks/groundingdino_prompt_sensitivity.ipynb) with a CUDA runtime. Consult [requirements.txt](requirements.txt) and the [upstream model](https://github.com/IDEA-Research/GroundingDINO).
2. The first cells document several setup attempts. Clone the upstream repository under `/content/GroundingDINO`, install the dependencies and download the Swin-T OGC checkpoint to `/content/weights/groundingdino_swint_ogc.pth`. Use the consolidated model loader after restarting the runtime. The earlier loader assumes a different checkout path.
3. Supply your own `/content/scene_01.jpg` through `scene_09.jpg`. For a minimal run, use scene 01 with experiments 5 and 18. Add scene 02 for experiment 17. Select cells by their numbered comments, as some setup numbers repeat.
4. For a new dataset, regenerate the summary from actual predictions. Experiments 14 and 21 contain manually entered historical rows. Running them unchanged will export the old numbers.

## Evidence and scope

The submission includes a two-page report, a slide deck and a Colab notebook. Slides 5–6 cover vocabulary and scores, 7–9 cover phrasing and attributes, and 10–12 cover local objects, scene comparisons and thresholds. Experiment numbers refer to cell comments.

- The submitted notebook preserves an early `BertModel.get_head_mask` attribute error. A later setup cell pins `transformers==4.35.2` and provides a restart path. The saved outputs do not verify which change resolved the error.

- The photo panels above are figures from slides 11, 7 and 10. The full-resolution source photographs remain private and notebook outputs are cleared. Original figures are linked for inspection. The reported values are historical observations, not a fresh GPU run.
- The report (Table 1) and slide 5 list 0.900 for `white car.` while both notebook summaries list 0.650. The separate color test used a lower cutoff. Only the consistent count is plotted. The threshold chart is transcribed from the original figure.
- The notebook reports a zero placeholder when no boxes survive. A mean over an empty set is undefined.
- Keep private images and credentials out of version control. Revoke any previously exposed token. See [security guidance](SECURITY.md).

[MIT license](LICENSE) · Upstream models and datasets retain their respective terms.
