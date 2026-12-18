# Anti-spoofing models

`2.7_80x80_MiniFASNetV2.onnx` and `4_0_0_80x80_MiniFASNetV1SE.onnx` are the pretrained
MiniFASNet weights from [minivision-ai/Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing)
(Apache License 2.0, see `LICENSE-Silent-Face-Anti-Spoofing`), converted from PyTorch `.pth` to ONNX
with a softmax output layer added. The converted outputs match the originals to ~1e-9.
Class order is `[spoof, real, spoof]`; index 1 is "real".
