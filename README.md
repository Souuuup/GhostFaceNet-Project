# Reproducing GhostFaceNets: evaluation of the authors' pretrained models

**Author:** Kenneth Yang · **Course:** CS-4710-0

This project reproduces the evaluation results of

> M. Alansari, O. Abdul Hay, S. Javed, A. Shoufan, Y. Zweiri and N. Werghi,
> "GhostFaceNets: Lightweight Face Recognition Model From Cheap Operations,"
> *IEEE Access*, vol. 11, pp. 35429–35446, 2023. doi:10.1109/ACCESS.2023.3266068
> Official code: https://github.com/HamadYA/GhostFaceNets

GhostFaceNets are lightweight face-recognition networks (roughly 60 to 275 MFLOPs) built from Ghost modules.
We load the authors' released pretrained weights, evaluate six of the models on three standard face-verification
benchmarks, and compare our numbers with the ones reported in the paper.

## What was and was not done

| | Status |
|---|---|
| Evaluate pretrained models on LFW, CFP-FP and AgeDB-30 (6 models, with and without flip-test augmentation) | Done |
| Compare with the paper's Table 7 (width 1.3) and Table 1 (width ablation) | Done |
| Check parameter counts against the paper | Done |
| FLOPs measurement (notebook section 7) | Done |
| TensorFlow Lite quantization experiment (notebook section 8, one model) | Done |
| **Retraining from scratch** | **Not done.** Training uses MS1MV2/MS1MV3 (5 million+ images, 85,000+ identities) for 50 epochs on a GPU. This is far beyond free Colab limits, so all results come from the released checkpoints. |

Every "ours" number in this README comes from an experiment run for this project; "paper" numbers are copied from the paper.

## Repository contents

Suggested layout (adjust to match your repository):

```
.
├── README.md
├── ghostfacenets_eval_colab_clean.ipynb   # the whole pipeline, run on Google Colab
├── paper/                                 # the original paper (PDF)
└── results/
    ├── results.csv                        # all 36 evaluation runs
    ├── flops.csv                          # (after running notebook section 7)
    ├── quant_results.csv                  # (after running notebook section 8)
    └── accuracy_vs_flops.png              # (after running notebook section 7)
```

## Quick start (Google Colab)

1. Open `ghostfacenets_eval_colab_clean.ipynb` in Google Colab (upload it, or use
   `https://colab.research.google.com/github/<user>/<repo>/blob/main/ghostfacenets_eval_colab_clean.ipynb`).
2. A GPU runtime (*Runtime > Change runtime type*) is recommended for the Keras evaluation in section 5. The FLOPs
   and TensorFlow Lite sections only need a CPU.
3. Run the cells **top to bottom, once**. Allow Google Drive access when asked. Do not use "Run all" more than once
   in a session.
4. Results are written to `MyDrive/ghostfacenets_results/` in your Google Drive.

Colab speed varies a lot: the 36 evaluation runs added up to about 27 minutes in one session and about 4 hours in the fresh
end-to-end run (individual runs ranged from under a minute to about 30 minutes), so allow several hours on a free runtime.
Installation and downloads add a few minutes.
Every download and conversion step skips work that is already done. The evaluation loop resumes from
`results.csv` in Drive, so a disconnect only costs the run in progress. Delete the CSV to start fresh.

No local installation is needed or supported (see *Limitations*).

## Tested environment

| Component | Version |
|---|---|
| Platform | Google Colab |
| Python | 3.13.16 |
| TensorFlow | 2.21.0 |
| NumPy | 2.4.6 |
| SciPy | 1.16.3 |
| tf_keras | 2.21.0 |

These versions were printed by the notebook in the fresh end-to-end run, which had a GPU attached. The notebook prints them in section 1. Extra packages: `tf_keras`, `keras_cv_attention_models`, `glob2`,
`scikit-image` (installed by the notebook). The paper's own setup was Python 3.9.13, Keras, one RTX 3080 GPU.

## Data

No training data is used. The evaluation sets are standard verification benchmarks stored as 112×112 aligned faces
in `.bin` files:

| Test set | What it tests | Source used here |
|---|---|---|
| LFW | Face verification on web photos | `lfw.bin` from the Keras_insightface release v1.0.0 (link in the GhostFaceNets README) |
| CFP-FP | Frontal-to-profile pose changes | `cfp_fp.bin` from the Hugging Face mirror `gaunernst/face-recognition-eval` |
| AgeDB-30 | Large age gaps (30 years) | `agedb_30.bin` from the same Hugging Face mirror |

**Notes**
* The Hugging Face mirror is a third-party source. The original files ship inside the MS1M-ArcFace archive on the
  insightface dataset page, which the GhostFaceNets README links to.
* The mirrored files store images in a layout TensorFlow cannot batch. The notebook reformats them with the
  repository's own `prepare_data.py -T`. That script then tries to convert the training set and stops with
  `No module named 'mxnet'`. This final error is expected and harmless, since only the test files are needed.
* The MS-Celeb-1M dataset was withdrawn by its publisher in 2019. This project does not download or redistribute any
  training data.

## Pretrained models

Weights are downloaded by the notebook from the authors' GitHub releases
(`https://github.com/HamadYA/GhostFaceNets/releases/download/<tag>/<file>`):

| Notebook name | Paper name | Release file |
|---|---|---|
| `V1-1.3-1_ArcFace_MS1MV3` | GhostFaceNetV1-1 (MS1MV3) | `v1.2/GhostFaceNet_W1.3_S1_ArcFace.h5` |
| `V1-1.3-2_ArcFace_MS1MV3` | GhostFaceNetV1-2 (MS1MV3) | `v1.3/GhostFaceNet_W1.3_S2_ArcFace.h5` |
| `V1-1.3-1_ArcFace_MS1MV2` | GhostFaceNetV1-1 (MS1MV2) | `v1.4/GN_W1.3_S1_ArcFace_epoch46.h5` |
| `V1-1.3-2_ArcFace_MS1MV2` | GhostFaceNetV1-2 (MS1MV2) | `v1.5/GN_W1.3_S2_ArcFace_epoch48.h5` |
| `V1-0.5-2_ArcFace_MS1MV2` | width 0.5, stride 2 (paper Table 1) | `v1.0/GN_W0.5_S2_ArcFace_epoch16.h5` |
| `V1-1.0-2_ArcFace_MS1MV2` | width 1.0, stride 2 (paper Table 1) | `v1.1/GN_W1_S2_ArcFace_epoch18.h5` |

Naming: `V1-<width>-<stem stride>`. In the paper, "V1-1" and "V1-2" mean stride 1 and stride 2 at width 1.3.
All models use ArcFace loss.

## What the notebook does

1. **Environment** (section 1): sets `TF_USE_LEGACY_KERAS=1`, installs packages, prints library versions.
2. **Code** (section 2): clones the official repository.
3. **Data and weights** (section 3): downloads and reformats the test sets, downloads the six models.
4. **Compatibility patches** (section 4): see below.
5. **Evaluation** (section 5): runs every model on every test set with `flip` on and off and saves `results.csv`.
6. **Analysis** (section 6): differences from the paper, per-model summary, effect of flip.
7. **Model cost** (section 7): parameter and FLOPs comparison with the paper, accuracy-vs-FLOPs plot.
8. **Quantization** (section 8): converts one model to TensorFlow Lite in four precisions and measures size, latency
   and accuracy.
9. **Save** (section 9): copies the analysed tables to Google Drive.

### Metrics

Verification accuracy: given two face images, decide whether they show the same person (cosine distance between
512-dimensional embeddings). The repository's evaluator prints two numbers, and both are stored:

* `accuracy_pct`: best-threshold accuracy. The threshold is picked on the test data, so this is slightly optimistic.
  This is the column compared with the paper in the tables below.
* `pca_accuracy_pct`: 10-fold cross-validated accuracy, which is stricter.

`flip=True` also scores each image's mirror and combines the embeddings (flip-test augmentation). The paper does
not say whether it used this, so both settings are reported.

### Compatibility patches

The authors' `evals.py` predates current library versions. Two small patches let it run; neither touches the models
or the verification accuracy:

* `np.alltrue = np.all`, because NumPy 2 removed `np.alltrue`.
* `scipy.interpolate.interp1d` is told to use `"linear"` instead of `"slinear"`, because newer SciPy rejects
  duplicate x-values. This only affects the TAR@FAR value the repository computes internally, which is not used here.

Keras 3 (the Colab default) cannot load the repository's old `.h5` models, so the notebook switches TensorFlow to
Keras 2 behavior with `TF_USE_LEGACY_KERAS=1` and the `tf_keras` package.

## Results

Accuracy (%) from `results/results.csv`. "Paper" is Table 7 for the width-1.3 models and Table 1 for the width 0.5
and 1.0 models.

### LFW

| Model | Paper | Ours (flip on) | Ours (flip off) | Ours (flip on) − paper |
|---|---:|---:|---:|---:|
| `V1-1.3-1_ArcFace_MS1MV3` | 99.73 | 99.78 | 99.78 | +0.05 |
| `V1-1.3-2_ArcFace_MS1MV3` | 99.68 | 99.72 | 99.70 | +0.04 |
| `V1-1.3-1_ArcFace_MS1MV2` | 99.77 | 99.77 | 99.78 | 0.00 |
| `V1-1.3-2_ArcFace_MS1MV2` | 99.65 | 99.60 | 99.63 | -0.05 |
| `V1-0.5-2_ArcFace_MS1MV2` | 98.78 | 98.73 | 98.77 | -0.05 |
| `V1-1.0-2_ArcFace_MS1MV2` | 99.38 | 96.30 | 96.25 | -3.08 |

### CFP-FP

| Model | Paper | Ours (flip on) | Ours (flip off) | Ours (flip on) − paper |
|---|---:|---:|---:|---:|
| `V1-1.3-1_ArcFace_MS1MV3` | 96.83 | 97.83 | 97.70 | +1.00 |
| `V1-1.3-2_ArcFace_MS1MV3` | 93.31 | 95.94 | 95.49 | +2.63 |
| `V1-1.3-1_ArcFace_MS1MV2` | 95.64 | 96.00 | 95.74 | +0.36 |
| `V1-1.3-2_ArcFace_MS1MV2` | 91.51 | 93.89 | 93.69 | +2.38 |
| `V1-0.5-2_ArcFace_MS1MV2` | 83.40 | 85.74 | 85.53 | +2.34 |
| `V1-1.0-2_ArcFace_MS1MV2` | 88.81 | 80.33 | 79.21 | -8.48 |

### AgeDB-30

| Model | Paper | Ours (flip on) | Ours (flip off) | Ours (flip on) − paper |
|---|---:|---:|---:|---:|
| `V1-1.3-1_ArcFace_MS1MV3` | 98.00 | 98.00 | 97.80 | 0.00 |
| `V1-1.3-2_ArcFace_MS1MV3` | 96.92 | 96.92 | 96.75 | 0.00 |
| `V1-1.3-1_ArcFace_MS1MV2` | 97.58 | 97.55 | 97.47 | -0.03 |
| `V1-1.3-2_ArcFace_MS1MV2` | 96.18 | 96.20 | 96.07 | +0.02 |
| `V1-0.5-2_ArcFace_MS1MV2` | 91.13 | 91.13 | 91.02 | 0.00 |
| `V1-1.0-2_ArcFace_MS1MV2` | 94.85 | 78.77 | 77.72 | -16.08 |

### Parameter counts

| Model | Parameters (ours) | Parameters (paper) | Difference |
|---|---:|---:|---:|
| `V1-1.3-1_ArcFace_MS1MV3` | 4,088,812 | 4,090,000 | -0.03% |
| `V1-1.3-2_ArcFace_MS1MV3` | 4,066,900 | 4,056,312 | +0.26% |
| `V1-1.3-1_ArcFace_MS1MV2` | 4,088,812 | 4,090,000 | -0.03% |
| `V1-1.3-2_ArcFace_MS1MV2` | 4,066,388 | 4,056,312 | +0.25% |
| `V1-0.5-2_ArcFace_MS1MV2` | 722,364 | 718,484 | +0.54% |
| `V1-1.0-2_ArcFace_MS1MV2` | 2,496,336 | 2,488,580 | +0.31% |

### Findings

* **LFW and AgeDB-30 reproduce closely** for five of the six models, usually within about 0.05 percentage points of
  the paper (flip on).
* **CFP-FP is higher than the paper** for all five of those models (by 0.4 to 2.6 points), while LFW and AgeDB-30
  match. Turning flip off does not remove the gap. Candidate causes, none confirmed: the third-party `cfp_fp.bin`
  file, an evaluation-protocol difference the paper does not describe, or released weights that differ from the
  ones behind the paper's tables. The fact that five separately trained checkpoints show the same shift on only
  one dataset points toward the data file or protocol.
* **The width-1.0 model did not reproduce** (LFW about 3 points low, CFP-FP about 8 low, AgeDB-30 about 16 low).
  Its parameter count is within 0.3% of the paper's, so the architecture is right, but the released file
  (`epoch18`) does not reproduce the paper's Table 1 row. We do not know why.
* **Architectures match the paper.** Parameter counts are within about 0.5% for all six models.
* **Flip-test augmentation** gives a small positive change on CFP-FP and AgeDB-30 (about +0.1 to +0.5 points for the
  five models that reproduced, about +1 for the width-1.0 model) and a mixed sign on LFW.
* **Training data matters.** On CFP-FP the MS1MV3 models beat their MS1MV2 counterparts, consistent with the
  paper's remark about MS1MV3.

### Inconsistencies noticed in the paper and README

* The GitHub README lists LFW 99.783 for the width-0.5 model, while the paper's Table 1 gives 98.783 (we measured
  98.73), so the README appears to contain a typo.
* The paper's Table 2 row for V1-2 with ArcFace shows AgeDB-30 98.783 and CFP-FP 91.13, which contradicts its
  Tables 1 and 7 (96.18 and 91.51).
* The paper gives 59.494M FLOPs for the V1-2 width-1.3 model in Table 1 but 60.296M in Table 7.

## Extensions

### Model cost: FLOPs (notebook section 7)

FLOPs for one 112×112 image, measured with TensorFlow's profiler. The profiler counts a multiply and an add
separately; most papers count a multiply-add as one FLOP, which is half as many.

| Model | Profiler count (M) | Profiler count / 2 (M) | Paper (M) | (Profiler / 2) vs paper |
|---|---:|---:|---:|---:|
| `V1-1.3-1_ArcFace_MS1MV3` | 435.1 | 217.6 | 215.7 | +0.9% |
| `V1-1.3-2_ArcFace_MS1MV3` | 121.6 | 60.8 | 60.3 | +0.8% |
| `V1-1.3-1_ArcFace_MS1MV2` | 435.1 | 217.6 | 215.7 | +0.9% |
| `V1-1.3-2_ArcFace_MS1MV2` | 121.6 | 60.8 | 60.3 | +0.8% |
| `V1-0.5-2_ArcFace_MS1MV2` | 22.6 | 11.3 | 10.8 | +4.6% |
| `V1-1.0-2_ArcFace_MS1MV2` | 75.7 | 37.8 | 36.8 | +2.7% |

* The raw profiler count is about 2.0 to 2.1 times the paper's figures, and **half of it matches the paper within
  1% (width 1.3), 3% (width 1.0) and 5% (width 0.5)**. The paper therefore appears to count multiply-adds. This
  reproduces the paper's claimed cost (about 60 MFLOPs for stride 2 and about 216 MFLOPs for stride 1 at width 1.3).
* For the V1-2 width-1.3 model our figure (60.8 M) is closer to the paper's Table 7 value (60.296 M) than to its
  Table 1 value (59.494 M), which disagree with each other.
* Models with the same architecture have the same FLOPs regardless of training set (MS1MV2 or MS1MV3).
* **Stride trade-off** (MS1MV3 models): stride 1 costs about 3.6 times the FLOPs of stride 2 and gains about +1.9
  points on CFP-FP, +1.1 on AgeDB-30 and +0.07 on LFW.

![Accuracy versus FLOPs](results/accuracy_vs_flops.png)

Filled markers are our measurements (flip on) and hollow markers are the paper's values. The two agree except for
the width-1.0 model, whose checkpoint did not reproduce, and for CFP-FP, where ours is higher.

### TensorFlow Lite quantization (notebook section 8)

One model (`V1-1.3-2_ArcFace_MS1MV3`, about 61 MFLOPs) converted four ways and evaluated on LFW and AgeDB-30 (the
notebook's default; add `"cfp_fp"` to `QUANT_DATASETS` to include CFP-FP). Accuracy is best-threshold accuracy with
flip off. Latency is one image, one CPU thread, on the Colab CPU, so compare the variants with each other, **not**
with the paper's phone timings (the paper reports 22 ms for this model on an ARM phone). Latency also varies between
Colab sessions (an earlier session measured 3.12 ms for float32), so treat the ratios as approximate.
`int8_static` was calibrated with 200 LFW images.

| Variant | Size (MB) | CPU latency (ms/image) | LFW | AgeDB-30 |
|---|---:|---:|---:|---:|
| Keras float32 (reference, `.h5`) | n/a | n/a | 99.70 | 96.75 |
| TFLite float32 | 16.18 | 3.68 | 99.70 | 96.75 |
| TFLite float16 | 8.17 | 3.80 | 99.70 | 96.75 |
| TFLite int8_dynamic | 4.47 | 5.00 | 99.72 | 96.72 |
| TFLite int8_static | 4.66 | 21.76 | 99.25 | 93.95 |

* **float32 TFLite reproduces the Keras accuracy exactly** (0.000 difference on both test sets), which validates
  the conversion and our evaluation wrapper.
* **float16** gives identical accuracy at half the size (8.17 MB). The paper's Table 8 lists 8.07 MB for this model,
  within about 1.3% of ours, which suggests the paper's sizes reflect 16-bit weights. That is an inference from
  the numbers, not something the paper states.
* **int8_dynamic** is 3.6 times smaller than float32 (4.47 MB) with best-threshold accuracy within 0.03 points.
  The stricter 10-fold figures in `quant_results.csv` show a small drop on AgeDB-30 (about 0.3 points) and none on LFW.
  On this CPU it was about 36% slower than float32 (5.00 vs 3.68 ms).
* **int8_static** was both less accurate (−0.45 on LFW, −2.8 on AgeDB-30) and about 6 times slower
  (21.8 ms). We did not investigate why. Two untested possibilities are calibration on LFW only, which contains
  frontal web photos, and layers falling back to slow float operations on this CPU.
* Overall, on this CPU the best trade-off is **int8_dynamic for storage** and **float32 or float16 for speed and
  exact accuracy**. These conclusions come from one model on one CPU.

## Limitations

* **No retraining.** Results reflect the authors' released checkpoints, not our own training.
* **Third-party test files** for CFP-FP and AgeDB-30; see the Data section.
* **One checkpoint did not reproduce** (width 1.0) and the CFP-FP offset is unexplained.
* **Best-threshold accuracy** is optimistic; the 10-fold numbers in `results.csv` are stricter.
* **Tested on Colab only.** Setting up the repository's old dependencies in a local Python 3.9 virtual environment on
  Windows was not successful here, so no local instructions are given.
* Only three of the paper's benchmarks were evaluated. CA-LFW, CP-LFW, CFP-FF, VGG2-FP, IJB-B, IJB-C and MegaFace
  need larger or access-restricted data.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `EOFError: No data left in file` on a `.bin` file | The download failed and left an empty file. Delete it and rerun the data cell. The notebook now checks file size. |
| `ValueError: Can't convert non-rectangular Python sequence to Tensor` | The test file was not reformatted. Rerun the data cell, which runs `prepare_data.py -T`. |
| `ValueError: Expect x to not have duplicates` | The SciPy patch cell has not been run. Run section 4 before section 5. |
| `RecursionError` in `_interp1d_compat` | An older version of the patch cell was run twice. Use the current notebook, or restart the runtime and run each cell once. |
| `AttributeError: np.alltrue` | The NumPy patch is missing. Run section 4. |
| Keras errors when loading `.h5` files | `TF_USE_LEGACY_KERAS` was set after TensorFlow was imported. Restart the runtime and run the first code cell first. |
| `No module named 'mxnet'` printed during data preparation | Expected and harmless (see Data). |

## References

1. M. Alansari, O. Abdul Hay, S. Javed, A. Shoufan, Y. Zweiri and N. Werghi, "GhostFaceNets: Lightweight Face Recognition Model From Cheap Operations," *IEEE Access*, vol. 11, pp. 35429–35446, 2023.
2. GhostFaceNets code and pretrained weights: https://github.com/HamadYA/GhostFaceNets
3. G. B. Huang, M. Mattar, T. Berg and E. Learned-Miller, "Labeled faces in the wild: A database for studying face recognition in unconstrained environments," *Workshop on Faces in Real-Life Images*, 2008. (LFW)
4. S. Sengupta, J.-C. Chen, C. Castillo, V. M. Patel, R. Chellappa and D. W. Jacobs, "Frontal to profile face verification in the wild," *WACV*, 2016. (CFP-FP)
5. S. Moschoglou, A. Papaioannou, C. Sagonas, J. Deng, I. Kotsia and S. Zafeiriou, "AgeDB: The first manually collected, in-the-wild age database," *CVPR Workshops*, 2017, pp. 51–59. (AgeDB-30)
6. J. Deng, J. Guo, N. Xue and S. Zafeiriou, "ArcFace: Additive angular margin loss for deep face recognition," *CVPR*, 2019, pp. 4690–4699. (ArcFace loss; MS1MV2)
7. Y. Guo, L. Zhang, Y. Hu, X. He and J. Gao, "MS-Celeb-1M: A dataset and benchmark for large-scale face recognition," *ECCV*, 2016, pp. 87–102. (source of MS1MV2/MS1MV3; training data, not used here)
8. J. Deng, J. Guo, D. Zhang, Y. Deng, X. Lu and S. Shi, "Lightweight face recognition challenge," *ICCV Workshops*, 2019, pp. 2638–2646. (MS1MV3)
9. K. Han, Y. Wang, Q. Tian, J. Guo, C. Xu and C. Xu, "GhostNet: More features from cheap operations," *CVPR*, 2020, pp. 1580–1589.
10. Y. Tang, K. Han, J. Guo, C. Xu, C. Xu and Y. Wang, "GhostNetV2: Enhance cheap operation with long-range attention," *NeurIPS*, 2022.
11. Keras_insightface (source of `lfw.bin` and the evaluation code lineage): https://github.com/leondgarse/Keras_insightface
12. Hugging Face dataset mirror of the evaluation files: https://huggingface.co/datasets/gaunernst/face-recognition-eval
13. M. Abadi et al., "TensorFlow: Large-scale machine learning on heterogeneous distributed systems," 2015, arXiv:1603.04467.

## License and acknowledgements

The original paper is published under CC BY-NC-ND 4.0. The GhostFaceNets code and weights belong to their authors;
check the license in their repository before redistributing. This project adds only an evaluation notebook, result
files and documentation. Thanks to the GhostFaceNets authors for releasing code and pretrained models.
