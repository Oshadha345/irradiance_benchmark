# Checkpoint License and Attribution Notice

## License

Except for third-party material identified below, the trained checkpoint artifacts distributed in this Hugging Face repository are licensed by the benchmark authors under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International license](https://creativecommons.org/licenses/by-nc-sa/4.0/) (CC BY-NC-SA 4.0).

By using or redistributing these checkpoint artifacts, you agree to the license terms. In particular, you must provide attribution, may not use the material for commercial purposes, and must distribute adaptations under CC BY-NC-SA 4.0 or a license that Creative Commons has declared compatible.

## Required Attribution

- **Work:** A Controlled Visual-Backbone Benchmark for Multimodal Short-Term Solar Irradiance Forecasting - camera-ready model checkpoints
- **Creators:** Oshadha Samarakoon, Dushan Herath, Ishara Ranmandala, Dilshara Herath, Roshan Godaliyadda, Parakrama Ekanayake, and Vijitha Herath
- **Source:** https://huggingface.co/OoshadhaSam/solar-irradiance-visual-backbone-benchmark
- **Project:** https://oshadha345.github.io/irradiance_benchmark/
- **License:** https://creativecommons.org/licenses/by-nc-sa/4.0/

Please also cite the MERCon 2026 paper using the BibTeX entry in the model card.

## Modifications

The distributed checkpoints were produced by adapting ImageNet-pretrained visual backbones for multimodal, 10-minute-ahead solar irradiance regression. The benchmark replaces or bypasses the original classification interface, extracts and projects hierarchical visual features, combines them with a 40-step weather sequence encoded by an LSTM, and fine-tunes the resulting model on the Folsom or NREL training split. Checkpoints are exported from the selected training state to inference-only `safetensors`; optimizer, scheduler, scaler, and raw dataset state are excluded.

## Scope

This notice applies to the trained checkpoint artifacts in this model repository. It does not grant rights to or relicense:

- dataset images, weather measurements, or metadata, none of which are distributed here;
- source code, which is governed by the licenses in its repository and imported components;
- the paper, figures, or publisher-formatted manuscript; or
- third-party pretrained models and implementations beyond the rights granted by their original licensors.

## Third-Party Lineage

- MambaVision code is provided by NVIDIA under the NVIDIA Source Code License-NC. Its pretrained weights are released under CC BY-NC-SA 4.0. The MambaVision-derived checkpoints in this release remain non-commercial and ShareAlike.
- VMamba is provided under the MIT License.
- Spatial-Mamba is provided under the Apache License 2.0.
- The benchmark uses ConvNeXt and Swin implementations and initialization weights through `timm`; their upstream notices and terms continue to apply.
- `timm` is provided under the Apache License 2.0.

Upstream sources and direct links are listed in the model card. No upstream ImageNet checkpoint is redistributed as a standalone file in this release.
