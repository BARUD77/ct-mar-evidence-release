# Third-party code

| Files | Derived from | License of the source |
|---|---|---|
| `models/swin_unet/`, `models/swin_unet_feature_gating/`, `models/swin_unet_three_channel/` | Swin-Unet, H. Cao et al. (<https://github.com/HuCaoFighting/Swin-Unet>), which builds on the Swin Transformer | Swin-Unet: no license file found (checked 2026-11-30); Swin Transformer: MIT |
| `models/swin_unet_v2/`, `models/swin_unet_v2_SPADE_multiscale_soft_art_map/`, `models/swin_unet_dual/` | Swin-Unet layout with Swin Transformer V2 attention (<https://github.com/microsoft/Swin-Transformer>) | Swin Transformer: MIT |
| `models/pix2pix.py` | pytorch-CycleGAN-and-pix2pix (<https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix>), `models/networks.py` | see the upstream LICENSE |
| `models/redcnn.py` | re-implementation of RED-CNN (Chen et al., IEEE TMI 2017) | own implementation |
| `aapm_metrics.py` | measures adapted from the AAPM CT-MAR official evaluation code (not official) | see the challenge terms |

## Not redistributed

| Code | Source | Reason |
|---|---|---|
| ACDNet port (`models/acdnet/`) | H. Wang et al., IJCAI 2022, <https://github.com/hongwang01/ACDNet> | no license in the upstream repository |
| OSCNet+ port (`models/oscnet/`) | H. Wang et al., <https://github.com/hongwang01/OSCNet> | upstream README: "for academic use only, not for any commercial purposes" |
| MARMamba (`MARMAMBA/`) | Qu et al., IEEE TRPMS | not used for any result in the paper; third-party code |
| Official AAPM evaluation code (`aapm_evaluation/`) | challenge organizers | distributed by the organizers |

Changes in our ACDNet and OSCNet+ ports relative to the official files (network math unchanged): hyper-parameters as
keyword arguments with the original defaults; dictionary initialisation (`.mat`) loaded relative to the module;
deprecated PyTorch calls replaced by equivalents (`torch.FloatTensor` -> `torch.tensor(dtype=float32)`, `torch.norm` ->
`torch.linalg.vector_norm`); parameters created from expanded or shared tensors are cloned at initialisation; images
are scaled to the original [0, 255] range inside the wrapper.
