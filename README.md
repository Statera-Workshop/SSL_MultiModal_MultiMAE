# SSL_MultiModal_MultiMAE

<!-- registry:begin (Physical AI Model Taxonomy & Registry v1.3, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `representation.cross_modal_embedding` |
| Learning paradigm (method) | self_supervised |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **pass**, seed repeats 4/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 3).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | KITTI object RGB + projected LiDAR depth (pre-training); KITTI-STEP segmentation probe |
| Verdict | **pass** - converged, probe above random-init |
| Metric | seg-probe val mIoU (19 classes) = **0.1403** (reference: chance / trivial baseline = 0.1154) |
| Training loss, first 10 % → last 10 % | 1.91022 → 1.10036 |
| Compute | 0.018 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 4/4 pass |

![training loss](results/curve.png)

## Notes

MultiMAE (Bachmann et al. 2022): RGB + LiDAR depth, patch 16, 1/4 of all tokens visible (split across modalities by Dirichlet(1)), shared encoder, one cross-attention + one self-attention decoder per modality; RGB normalised pixels, depth (log metres) only on pixels with a LiDAR return. Workshop: depth = sparse projected LiDAR (paper: pseudo labels), no semantic modality; pre-training 4000 steps x 32; probe 1500 steps, 5027 train / 2981 val frames; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/ssl_dense.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/ssl_dense.py --model multimae
python - <<'EOF'
import json; print(json.load(open("runs/ssl_multimae/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
