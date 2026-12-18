# Out-of-Context Detection Project Outline

Updated Dec 9, 2026

## Goals

We test whether object detectors trained on COCO rely on the scene around an object. We paste the same COCO object into a scene that fits it and a scene that doesn't, once with a hard paste and once with a blended paste. Then we measure how each detector's confidence in the object's true class changes. The object's pixels are the same in every version, so a change in the output comes from the surroundings or from the paste edge. This is the computer vision course project "Does Context Fool Object Detectors?".

Terms used throughout:

- **Congruent scene:** a scene of a type the object belongs in, such as a refrigerator in a kitchen.
- **Incongruent scene:** a scene of a type it doesn't belong in, such as a refrigerator on a street. Position and size are still plausible.
- **Target score:** the detector's highest score for the object's true class among boxes that overlap the object (IoU ≥ 0.5).

## Research questions

| | Hypothesis | What it tests | How it's measured |
| --- | --- | --- | --- |
| H1 | An incongruent scene lowers the target score and recall | Whether the detector uses scene context to classify an object whose pixels don't change | For each object: its average score in incongruent scenes minus its average in congruent scenes. A negative result supports H1 |
| H2 | A hard paste lowers the target score more than a blended paste | Whether an artificial boundary around the object hurts detection. Edit quality here means the edge only: object pixels, position, lighting and color are the same in both pastes | For each object: its average score with a hard paste minus its average with a blended paste. A negative result supports H2 |
| H3 | The incongruent-scene drop is larger with a hard paste | Whether the detector leans more on context when the object's own boundary is degraded | For each object: its scene drop (incongruent minus congruent) with a hard paste, minus its scene drop with a blended paste. A negative result supports H3 |

**Worked example.** Illustrative target scores for one refrigerator's four pasted versions, shown as plain scores for readability (the analysis uses log-odds):

| | Hard paste | Blended paste |
| --- | --- | --- |
| Congruent scene (kitchen) | 0.95 | 0.97 |
| Incongruent scene (street) | 0.70 | 0.85 |

- **H1:** (0.70 + 0.85) / 2 − (0.95 + 0.97) / 2 = 0.775 − 0.96 = **−0.185**. The street lowered the score.
- **H2:** (0.95 + 0.70) / 2 − (0.97 + 0.85) / 2 = 0.825 − 0.91 = **−0.085**. The hard paste lowered the score.
- **H3:** (0.70 − 0.95) − (0.85 − 0.97) = −0.25 − (−0.12) = **−0.13**. The street hurt more with a hard paste.

These three numbers are computed for every object, then averaged over all objects. Each object is compared only with itself, which removes the differences between objects, such as a large, clear refrigerator versus a small clock.

- **Main measure:** the target score on a log-odds scale.
- **Secondary measures:** whether the detector names the right class at the object, and if not, whether it missed the object or called it something else.
- Each hypothesis is tested separately for each model. The two models are different architectures trained on the same data, so an effect that appears in both is not specific to one design.

| Milestone | Date | Done means |
| --- | --- | --- |
| Presentation | Dec 10, 2026 | Data downloaded and audited, environment working, a small pilot run through both detectors in a local Jupyter notebook |
| Detailed report | Dec 18, 2026 | Full image set frozen, rated, run, analyzed and written up |

## Decisions

| Topic | Decision |
| --- | --- |
| Task | Object detection on images we make by pasting COCO val2017 objects into other val2017 scenes |
| Models | `fasterrcnn_resnet50_fpn_v2` (torchvision) and `yolo26m` (Ultralytics), both pretrained on COCO train2017 |
| Main measure | If the object is correctly classified, we care about how the scene has edited the target score, on a log-odds scale |
| Secondary measures | If the object is incorrectly classified, we care whether the object was misclassified or missed entirely |
| Held fixed | The object's pixels: one eroded mask, one pixel size and one image size across all five versions |
| Scene manipulation | Scene type only. Position and size are always plausible. Congruent and incongruent hosts come from one shared pool of scene types |
| Paste manipulation | Hard (binary edge) and blended (edge feathered outward into the host) on the same eroded mask. Poisson blending and diffusion editing are not used, since both change the object's pixels |
| Categories | Movable objects with a clear home scene and at least two plausible incongruent scene types |
| Ratings | Each teammate rates every image for edit quality and scene congruity. Used as manipulation checks and for a fixed exclusion rule |
| Data | COCO val2017 images, instance annotations and captions |
| Compute | Local CPU is enough for the final run; Colab is optional |

## Study design

Each source object appears in five versions: its original photo, plus a 2 × 2 of scene type and paste type.

| Version | Scene | Paste |
| --- | --- | --- |
| Original | Its own photo | None |
| Congruent, hard | New scene of a congruent type | Hard |
| Congruent, blended | Same scene and position as above | Blended |
| Incongruent, hard | New scene of an incongruent type | Hard |
| Incongruent, blended | Same scene and position as above | Blended |

The 2 × 2 tests H1–H3. The original is the reference point: comparing it with the congruent, blended version shows the cost of pasting alone.

The working target is 6 obejct categories × 8 instances of each object × 5 versions = 240 images, 192 of them pasted. The audit and the pilot set the final numbers.

### How the design fits COCO

| COCO property | What the design does with it |
| --- | --- |
| Non-crowd objects have hand-drawn polygon masks | Cut-outs come straight from the annotations. Crowd annotations, which use RLE masks, are excluded |
| Polygons are loose, so a mask includes a thin rim of the source photo's background | Every mask is eroded by 2 px before pasting, so no source background is carried into the new scene |
| Masks cover only the visible part of an object | An occluded object would be pasted with parts missing, so every object must be fully visible: filtered by annotation, then checked by eye |
| Boxes are `[x, y, width, height]` in pixels | Boxes are converted to corners. The target box is the tight box of the eroded mask at its pasted position |
| Every instance of the 80 categories is annotated | We can confirm a host scene doesn't already contain the target category, and keep pastes off other annotated objects |
| Images have no scene labels, but each has about 5 captions | Scene type comes from captions: a whole-word keyword match in at least 2 captions, then a check by eye |
| val2017 has 603 different image sizes | Each version is saved at its source photo's exact width × height (see the next section) |
| Neither model was trained on val2017 | All objects and scenes come from val2017 |
| The 80 categories are both models' label space, with the same names in both libraries | A wrong-class prediction names another COCO category, and classes are compared by name |

### How the design fits the detectors

- **Both models rescale the whole image.** Faster R-CNN scales the short side to 800 px, with the long side capped at 1,333. YOLO scales the long side to 640 px. An object's size inside the network therefore depends on the image's dimensions as well as its own pixels. For Faster R-CNN, a 100 px object becomes 167 px in a 640 × 480 image but 187 px in a 640 × 427 one. So the host scene is resized and cropped to the source photo's width × height before pasting. The scene is rescaled; the object never is.
- **Both models see past the box.** Faster R-CNN classifies each box from feature-pyramid features whose receptive fields extend well beyond the box. YOLO's convolutional features also cover the area around each prediction. Scene pixels can therefore change class scores even when the object's pixels are identical, and this is the path H1 tests.
- **Sharp edges are strong features.** A hard paste adds an artificial contour exactly at the object's boundary, where the detector localizes and classifies it. H2 tests whether that edge alone matters.
- **One object can get several boxes of different classes.** The prediction rule picks the highest-scoring box at the object whatever its class. Every box down to a score of 0.001 is saved, so the target score is recorded even when another class wins.
- **The two models' scores are calibrated differently.** On the same TV, Faster R-CNN scores 1.0 and YOLO 0.92. Scores are compared within a model, never across models. Recall is reported over a range of thresholds as well as at 0.25.
- **Large, clear objects saturate the scores.** We ran both detectors on 80 unedited originals that pass the usable filter: 8 objects from each of 10 categories.
  - Faster R-CNN named the right class 97.5% of the time, with a median target score of 0.998.
  - YOLO named it 93.8% of the time, with a median of 0.916.

  Recall has little room to fall, so the main measure is the target score on a log-odds scale, where a drop from 0.998 to 0.98 is visible. The pilot also includes objects of 64–96 px, to see whether smaller objects are needed.

### Categories and objects

A category qualifies if:

1. it has at least 8 usable objects in val2017;
2. it has a clear home scene type;
3. it has at least two incongruent scene types where it can stand at its own pixel size in a plausible position.

Rule 3 rules out the large outdoor categories that top the raw counts (train, bus, giraffe, airplane, truck and zebra), because no incongruent scene type holds them at a believable size.

A usable object:

- is not a crowd annotation;
- doesn't touch the image border;
- is at least 96 px on both sides (64 px if the pilot shows the scores saturate);
- has no other box covering more than 5% of its box, unless that box is furniture the object rests on (dining table, bed, couch, bench or chair), since resting on a table is not occlusion;
- is fully visible, with a clean mask edge, when checked by eye.

Candidate categories with their usable counts at 96 px, before the check by eye:

| Category | Home scene | Overlap ≤ 5% from any box | Furniture overlap allowed |
| --- | --- | --- | --- |
| toilet | bathroom | 55 | 55 |
| tv | living room, bedroom | 44 | 49 |
| clock | living room, kitchen | 40 | 40 |
| refrigerator | kitchen | 25 | 28 |
| oven | kitchen | 20 | 27 |
| fire hydrant | street | 21 | 22 |
| stop sign | street | 21 | 21 |
| teddy bear | bedroom | 20 | 39 |
| sink | bathroom, kitchen | 19 | 19 |
| cup | kitchen | 6 | 43 |

Clock and cup are lower priority. Their links to a scene are weaker: clocks are common on streets, and cups appear wherever people eat.

Stop sign and parking meter fail rule 3. Their masks cover only the sign or meter head, without a pole, and at 96 px or more they are close-ups that fit no incongruent scene at their own pixel size. Motorcycle takes the stop sign's place as the second street category (14 usable objects at 96 px). For the pilot, an object must also take up at most 60% of its image's width and height, so it leaves room to be placed in a new scene; under that rule fire hydrant has only 6 objects, so the full set needs a looser limit for it.

### Scenes

The scene pool is kitchen, bathroom, living room, bedroom and street. Every scene type in the pool is congruent for at least one category and incongruent for at least one other. Congruent and incongruent hosts are therefore drawn from the same set of scene types, and differences in clutter, brightness or style between scene types are balanced across conditions.

Assignment used in the pilot (`SCENE_TABLE` in `src/pipeline.py`):

| Category | Congruent | Incongruent |
| --- | --- | --- |
| refrigerator | kitchen | bathroom, street |
| oven | kitchen | bedroom, street |
| toilet | bathroom | kitchen, street |
| tv | living room, bedroom | bathroom, street |
| fire hydrant | street | kitchen, living room |
| motorcycle | street | living room, kitchen |

Each object gets one congruent host and one incongruent host. A category's objects alternate between its two incongruent scene types.

Caption-confirmed hosts per scene type (at least 2 captions agree, one scene type only): kitchen 121, bathroom 155, living room 80, bedroom 19, street 424. Any image size works, since the host is resized to the source photo.

A host:

- doesn't contain the target category;
- is a color photo, with the same orientation (landscape or portrait) as the object's source photo;
- is caption-confirmed for exactly one scene type of the pool, so open-plan kitchen and living rooms are left out;
- has a spot where the object can stand at its own pixel size in a plausible position (see the placement rule below);
- leaves the pasted object off other annotated objects as far as possible;
- is used once in the whole set.

**Placement rule.** The object is never resized, so its fixed pixel size must be a plausible real size in the host. Host objects of known real height give the host's scale and its ground line: a standing person (1.7 m), chair (0.9 m), couch, bench, car, bicycle, motorcycle, refrigerator, oven, toilet or fire hydrant. A host qualifies when the object's implied real height there is within ×0.7–1.4 of its category's typical height (refrigerator 1.75 m, oven 0.9 m, toilet 0.75 m, fire hydrant 0.75 m, tv 0.5 m, motorcycle 1.1 m). The object then stands on the ground line of the best-matching reference, at the horizontal position that overlaps annotated host objects least. Every pilot category stands on the floor or ground; TVs too, since a TV raised to stand height with no stand under it looks like it floats. In the pilot, the final host was picked by eye from each object's qualifying hosts, and toilets in bathrooms were placed by hand, because a bathroom without a toilet rarely contains a reference object.

**Full set: placement by rule only.** The full set (`02b_full_set`) makes no choice by eye, so any effect we measure can't come from hand-picked scenes:

- **Objects.** The pilot's 12 objects come first, so the same objects can be compared under both placements. The rest are usable objects in seeded random order, skipping the pilot's rejects and gray source photos. Objects within 60% of the frame go first; when a category runs short (fire hydrant, motorcycle), the next-smallest are added.
- **Hosts.** The host is the first eligible host, in seeded random order, that passes the scale rule. A category's objects alternate between its scene types.
- **Fallback.** When no host of any allowed scene type passes the scale rule, the object keeps the position it had in its own photo, in the eligible host where that spot overlaps annotated objects least. The host is fitted to the source photo's size, so the object's place and size in the frame don't change.
- **Method.** `placements.csv` records the method for each placement, and the analysis checks H1 without the fallback objects.

For every paste, we record the brightness and contrast of a ring of host pixels around the object. This lets us check that congruent and incongruent placements are comparable.

### Pasting

1. Fill the object's polygon mask and erode it by 2 px. This one mask is used in all four pasted versions, and its tight box is the target box.
2. Resize the host to cover the source photo's width × height, then center-crop it to exactly that size.
3. Place the object at the chosen position without scaling it.
4. **Hard paste:** object pixels replace host pixels inside the eroded mask (binary alpha).
5. **Blended paste:** identical to the hard paste inside the eroded mask. The 2 px band that erosion removed is added back with an outward feather: alpha falls by 1/3 per pixel of distance from the eroded mask (about 0.67, then 0.33), only where the original annotation is. The object is the same in both pastes; only the boundary differs, a sharp cut versus a soft fade into the host.
6. Save all five versions as PNG, including the original decoded from its JPEG.

The feather points outward because an inward feather (alpha rising from 0 at the mask edge to 1 inside it) fades the object's own outer pixels into the host. That removes object evidence as well as the boundary. In the first pilot, an inward feather scored lower than the hard paste for every object, which tests "less object" rather than "a worse edge". The trade-off of the outward feather is that the band can hold a faint rim of the source background where the annotation polygon is loose, at no more than 2/3 opacity.

The 2 px erosion and 3 px feather are proposals, fixed after both teammates rate the pilot.

### Prediction rule and measures

1. Run each model on each image at its native size. Save every box with a score of at least 0.001, up to 300 per image, to `detections.csv`.
2. **Target score:** the highest score for the target class among boxes with IoU ≥ 0.5 against the target box, or 0 if there is none. For analysis, clip it to [0.001, 0.9999] and take the log-odds.
3. **Predicted class:** the class of the highest-scoring box with IoU ≥ 0.5 and a score of at least 0.25, or `no_detection` if there is none.
4. **Outcome:** correct if the predicted class is the target, misclassified if it is another class, missed if it is `no_detection`.
5. **Recall across thresholds:** recall is also computed at score thresholds from 0.05 to 0.95, since one threshold means different things for the two models.

The IoU of 0.5 and the score threshold of 0.25 are fixed now. The threshold curve covers other values, so nothing is tuned on the test conditions.

### Analysis

- The unit is the source object. Every comparison is made within an object, so differences between objects cancel.
- An object is excluded if either model gets its class wrong in the original photo, so both models are analyzed on the same objects. The number excluded is reported.
- For each model and hypothesis, compute the number in the "How it's measured" column of the research-questions table for each object, using log-odds target scores, then average over objects. Report a 95% bootstrap interval from 10,000 resamples of source objects.
- With about 48 objects, the H3 interval will be wide. H3 is reported as an estimate with its interval.
- The same three measures are repeated on the correct-class rate. Failures are broken down into missed and misclassified, with the wrong classes listed.
- **Scene match of wrong labels.** For each misclassification in an incongruent version, check whether the wrong class belongs to the host's scene type or to the object's home scene type. For example, a refrigerator on a street could be called "truck" (street) or "oven" (kitchen). A class belongs to a scene type if it is annotated in at least 10% of that type's caption-confirmed images. More host-scene labels than home-scene labels means the scene pulled the label toward itself, the most direct evidence of context use.
- The original and the congruent, blended version are compared to show the cost of pasting alone.
- Exploratory: object size, local background contrast and rated edit quality as moderators.
- **Every measure is about the one target object.** COCO's standard metric, mAP, is not used, because it scores every object in the image, including those in the host scene. A host with hard-to-detect objects would lower mAP even if the target object were detected exactly as well.

### Ratings

- Each teammate rates every image from 1 to 5 for edit quality and for scene congruity. The two are rated in separate passes, in random order, with file IDs that hide the condition.
- **Manipulation checks:** blended pastes should be rated higher than hard pastes on quality, and congruent scenes higher than incongruent ones on congruity.
- **Exclusion rule,** fixed before any detector results are viewed: drop an object if both raters score its congruent scene 2 or lower for congruity, or its incongruent scene 4 or higher.
- **Agreement:** weighted kappa between the two raters.
- **Blinding** is partial, because we designed the study and a hard paste is visible. The report says so.

## Pipeline

The choices are stored as small CSV files in Git, and a notebook renders the images from them. Any machine can rebuild the image set, and paste settings can change without redoing placements. The shared drive holds the rendered images as a cache.

| Step | Notebook | Writes |
| --- | --- | --- |
| 1. Audit categories and scenes | `01_data_audit` | Counts |
| 2. Choose objects and hosts | `02_data_creation` (pilot, by eye); `02b_full_set` (full set, by rule) | `objects.csv`, `scenes.csv` |
| 3. Choose positions (scale rule) | `02_data_creation`; `02b_full_set` | `placements.csv` |
| 4. Render the five versions | `02_data_creation`; `02b_full_set` | Images, `manifest.csv` |
| 5. Run both detectors | `03_inference` | `detections.csv`, `versions.json` |
| 6. Apply the prediction rule | `03_inference` | `predictions.csv` |
| 7. Rate images | `04_ratings` | `ratings.csv` |
| 8. Analyze | `05_analysis` | `results_h1_h3.csv`, figures |

Each run writes to its own folder, `outputs/<run>/`: `outputs/pilot/` for the pilot and `outputs/full/` for the full set. `03_inference` and `05_analysis` read the run named by the `OOC_RUN` environment variable, `full` by default. Rendered images are kept out of Git and can be rebuilt by running the run's 02 notebook.

There are two gates:

- **Pilot:** steps 2–6 on a few objects. The pilot fixes the minimum object size and the erosion and feather widths, and confirms that hard and blended pastes look different.
- **Freeze:** after step 4 on the full set. After the freeze, rating and inference run side by side and the images don't change.

The shared code lives in one module, `src/pipeline.py`, imported by every notebook. It covers mask cut-outs, pasting, model loading, IoU and the prediction rule, so the pilot and the full run use the same code.

## Requirements

The whole pipeline must run from Jupyter notebooks on both laptops, including a MacBook Pro, and on Colab.

### Data

| Data | Use | Size |
| --- | --- | --- |
| [COCO val2017 images](http://images.cocodataset.org/zips/val2017.zip) | Objects and host scenes | 5,000 images, about 1 GB ([source](https://docs.ultralytics.com/datasets/detect/coco)) |
| [COCO 2017 annotations](http://images.cocodataset.org/annotations/annotations_trainval2017.zip) | `instances_val2017.json` for masks and boxes; `captions_val2017.json` for scene types | About 240 MB zipped |

### Environment

- Python 3.11 in a conda environment, with `requirements.txt` pinned to the versions of the working environment (`pip freeze`).
- Packages: `torch`, `torchvision`, `ultralytics`, `pycocotools`, `opencv-python`, `numpy`, `pandas`, `pyarrow`, `pillow`, `matplotlib`, `jupyter`.
- Notebooks use relative paths and pick the available device (CUDA, Apple MPS or CPU).
- All final predictions come from one machine, with package versions saved next to the outputs. CPU is enough: both models together take about 10 seconds per image, so 240 images take about 40 minutes.
- `ultralytics` is licensed AGPL-3.0 ([source](https://github.com/ultralytics/ultralytics)).

Setup fixes:

- `coco_download.sh`: uncomment the `curl` lines so a fresh machine downloads the data.
- Colab setup cell: run the download script from the repo root, and replace the `cs682` folder path.

### Detector settings

- Score floor 0.001: `box_score_thresh` in torchvision, `conf` in Ultralytics.
- Up to 300 detections per image in both.
- Images are passed at native size; each library does its own resizing.
- Classes are compared by name. The two libraries number classes differently but use the same 80 names.

### Shared files

| File | Columns |
| --- | --- |
| `objects.csv` | object\_id, ann\_id, source\_image\_id, category, img\_w, img\_h, box\_x1, box\_y1, box\_x2, box\_y2 |
| `scenes.csv` | scene\_image\_id, scene\_type, captions\_agree, width, height |
| `placements.csv` | object\_id, scene\_condition, scene\_type, scene\_image\_id, x, y, method, reference, scale\_ratio, host\_overlap |
| `manifest.csv` | image\_id, file, object\_id, source\_image\_id, scene\_image\_id, scene\_type, scene\_condition, paste\_condition, category, box\_x1, box\_y1, box\_x2, box\_y2, bg\_luminance, bg\_contrast |
| `detections.csv` | image\_id, model, class\_name, score, x1, y1, x2, y2 |
| `predictions.csv` | image\_id, model, target\_score, target\_logodds, pred\_class, pred\_score, pred\_iou, outcome |
| `ratings.csv` | image\_id, rater, quality\_1to5, congruity\_1to5 |

- `scene_condition` is original, congruent or incongruent.
- `paste_condition` is none, hard or blended.
- `image_id` is random, so file names don't reveal the condition.

Code and CSV files live in Git. Images live in the shared drive.

## Schedule

Only the presentation and report dates are fixed.

| When (2026) | Work |
| --- | --- |
| Dec 9 | Shared module and setup fixes. Pilot: 2 categories × 2 objects (one 64–96 px, one at least 96 px) × 5 versions through both detectors |
| Dec 10 | Presentation |
| Dec 10–11 | Rate the pilot; fix the minimum size, erosion and feather. Choose categories, objects, hosts and positions; render and freeze |
| Dec 12–13 | Rate images and run detectors |
| Dec 14–15 | Analyze results |
| Dec 15–17 | Write the report |
| Dec 18 | Report due |

## Open questions

| Question | How to answer it | Needed by |
| --- | --- | --- |
| Which 6 categories? | Apply the three category rules to the candidates; check masks by eye | Dec 11, 2026 |
| Minimum object size: 96 or 64 px? | don't worry for now, will work on later if need | Dec 11, 2026 |
| Erosion and feather widths? | one teammate rates the pilot images by eye and proposes changes before continuing with the pipeline | Dec 11, 2026 |
| Final congruent and incongruent scene table? | whatever is already in the outline looks great :) | Dec 11, 2026 |
| Drop objects a model misses in their original photo? | we can't measure the baseline then, so ignore those objects yep | Dec 11, 2026 |
| Who takes which lane? | claude :) | Dec 10, 2026 |
| What must the presentation cover? | preliminary results of our pipeline without some minor refinements. We should see some congruent vs incongruent results. | Dec 10, 2026 |

## Risks

| Risk | Response |
| --- | --- |
| Scores saturate for large, clear objects, so effects are hard to see | Use log-odds target score as the main measure; include 64–96 px objects in the pilot; lower the minimum size if needed |
| Scenes differ in more than their type (clutter, brightness, contrast) | Use one shared scene pool where each type is both congruent and incongruent; record local background brightness and contrast |
| A category has too few clean objects | Allow overlap with furniture; swap the category or use fewer objects per category |
| COCO masks leave rough edges or background rims | Erode every mask by 2 px; reject bad masks by eye |
| Odd or mislabeled annotations: both models read two baseline clocks as a dining table, a cup or a bowl | Check every object by eye; run both detectors on the originals before the freeze |
| Hard and blended pastes look the same, so H2 cannot be tested | Both teammates rate the pilot before the full set is built |
| Bedroom has only 19 caption-confirmed hosts | Use it sparingly or replace it in the scene table |
| Few hosts pass the placement rule for some pairs: TVs in living rooms and bedrooms (most already contain a TV, 2 hosts per pilot object) and toilets in bathrooms (none) | Place those by hand, as the pilot does for toilets; for the full set, consider swapping the TV's congruent scene or placing TVs by hand |
| Raters know the study design | Hide condition IDs, randomize order, report agreement and partial blinding |
| About 48 objects give wide intervals, especially for H3 | Bootstrap by source object; report estimates with intervals |

## Sources

- [Zhang et al., Putting visual object recognition in context](https://pmc.ncbi.nlm.nih.gov/articles/PMC8459751/)
- [Acharya et al., Detecting out-of-context objects](https://ijcai.org/proceedings/2022/0089.pdf)
- [Lin et al., Microsoft COCO: Common objects in context](https://link.springer.com/chapter/10.1007/978-3-319-10602-1_48)
- Related datasets built with diffusion edits that replace the object: [COOCo paper](https://arxiv.org/pdf/2506.22274v2) and [dataset record](https://zenodo.org/records/17157850); [COinCO paper](https://arxiv.org/pdf/2506.00721v2) and [code](https://github.com/YangTianze009/COinCO)
- [torchvision Faster R-CNN v2](https://pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn_v2.html)
- [Ultralytics repository](https://github.com/ultralytics/ultralytics) and [COCO dataset page](https://docs.ultralytics.com/datasets/detect/coco)
