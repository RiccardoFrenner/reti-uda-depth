_base_ = ["../../../external/UDAPose/config/edpose.cfg.py"]

# Added modules are loaded before the released checkpoint with strict=False.
depth_augmented = True
depth_midas_hub = "/home/rfrenner/.cache/torch/hub/intel-isl_MiDaS_v3_1"
depth_student_name = "dpt_swin2_base_384"
depth_student_initial_checkpoint = "/mnt/corsair/models/depth/dpt_swin2_base_384.pt"
depth_student_checkpoint = "/mnt/lexar4tb/depth_udapose/checkpoints/depthadapt-swin2b384.pt"
depth_retinex_enabled = True
depth_retinex_checkpoint = '/mnt/lexar4tb/depth_udapose/checkpoints/ggretinex-lolreal.pt'
depth_geometry_enabled = True
depth_reliability_gated = False
depth_geometry_reliability_enabled = False
retinex_source_root = "/mnt/lexar4tb/depth_udapose/external/Retinexformer"
retinex_checkpoint = "/mnt/lexar4tb/depth_udapose/external/retinexformer_weights/LOL_v2_real.pth"
freeze_depth = True

# New consumers learn first; later controlled runs may unfreeze the student.
lr = 1e-5
lr_backbone = 1e-5
batch_size = 1
epochs = 12
lr_drop = 8
use_checkpoint = True
