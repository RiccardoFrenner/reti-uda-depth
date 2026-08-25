# Depth-augmented UDAPose

Implements leakage-safe MiDaS teacher/student, GG-LLERF-style hierarchical RetinexFormer fusion, and a DFormerv2-inspired relative-depth prior in the existing UDAPose Swin backbone.
The ED-Pose decoder and UDAPose training/evaluation protocol remain unchanged.

## Current scientific baseline

| Experiment | Mode | WL | LL-A | LL-N | LL-H | LL-E | A7M3 | RICOH3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ours (+ggretinex+gsa-swin)` | official full | 65.05 | **27.56** | 38.37 | **28.42** | **13.14** | **55.09** | **52.13** |


## Architecture

The teacher is official MiDaS v3.1 BEiT-L/512. The inference student is official
MiDaS v3.1 SwinV2-B/384, adapted to predict the teacher's raw relative inverse
depth from low-light input. Distillation uses median/MAD normalized Smooth-L1
plus a modest gradient term; it does not pretend the prediction is metric depth.

RetinexFormer remains the official stage-1 LOL-v2-real model
(`n_feat=40`, `num_blocks=[1,2,2]`). Channel cross-attention fuses the student's
three hierarchical features at the two encoder levels and bottleneck. Every new
fusion residual gate starts at exactly zero.

Swin receives a robustly normalized scalar depth map aligned to its exact padded
RGB tensor. Each window forms pairwise absolute depth distance plus normalized
spatial distance and adds a learned per-head decay to attention logits. The
strength starts at exactly zero; a tested depth-disabled call is bitwise equal
to the original backbone. DCA/deformable attention and the ED-Pose decoder are
untouched.


## Reproduction

```bash
PYTHONPATH=. .venv/bin/python research/depth_udapose/scripts/build_manifest.py
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. .venv/bin/python \
  research/depth_udapose/scripts/cache_teacher_depth.py
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. .venv/bin/python \
  research/depth_udapose/scripts/train_depth_student.py
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. .venv/bin/python \
  research/depth_udapose/scripts/train_retinex_fusion.py
```
