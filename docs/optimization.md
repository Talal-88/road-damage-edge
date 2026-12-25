# Optimization

The finished files are part of the release. To use the compressed model, set `model.weights` in
[configs/default.yaml](../configs/default.yaml) to `weights/road-damage-robust-int8.onnx` and
`unfamiliar.memory` to `weights/road-damage-robust-int8-memory.npz`. Both are downloaded on first use. The
steps below show how the files were made.

## ONNX

```powershell
uv run rde export weights\road-damage-robust.pt
```

This writes `weights\road-damage-robust.onnx`. With this file, ONNX Runtime runs the network instead of
PyTorch.

The input size is fixed at 640 x 640 and photos are processed one at a time, which suits a CPU.

## INT8

```powershell
uv run rde quantize weights\road-damage-robust.onnx weights\road-damage-robust-int8.onnx
```

This stores most numbers in 8 bits instead of 32. It needs the prepared dataset, because 64 training
photos are used to measure the range of values in every layer. Validation and test photos are never used.

Two choices matter:

- **The last layers stay in float.** The final box math mixes pixel positions (0 to 640) with scores
  (0 to 1). With one 8-bit scale for both, every score would round to zero.
- **Weights use 7 bits of range.** CPUs without VNNI instructions add pairs of 8-bit products in 16 bits,
  which can overflow. In a trial on such a CPU, with the last layers compressed too, 8-bit weights scored
  0.579 mAP50 on 300 validation photos and 7-bit weights 0.652. The uncompressed model scored 0.662. The
  overflow gives no error, only worse detections.

## Speed and size

```powershell
uv run rde benchmark weights\road-damage-robust.pt weights\road-damage-robust.onnx weights\road-damage-robust-int8.onnx --output results\speed.json
```

Measured on a laptop with an AMD Ryzen 7 7730U (8 cores, no VNNI), Windows 11, plugged in:

| Model | Size | 1 thread | 8 threads |
|---|---|---|---|
| PyTorch | 5.5 MB | 201 ms | 66 ms |
| ONNX | 10.6 MB | 151 ms | 43 ms |
| ONNX INT8 | 3.3 MB | 110 ms | 36 ms |

- **How it is measured:** the median of 30 runs of the network alone, on one 640 x 640 input. Loading the
  photo and removing duplicate boxes are not included. The models take turns, each in its own process.
- **PyTorch file size:** the `.pt` file stores 16-bit numbers and the ONNX file 32-bit ones, so it is
  smaller, but both compute in 32 bits.
- **Spread:** with 8 threads, INT8 took 35 to 40 ms in three measurements. The lead over plain ONNX is
  small there, and clearer with one thread.
- **Other computers:** a CPU with VNNI should gain more from INT8. That has not been measured.

## Accuracy

mAP50 of the robust model on the 1,791 test photos, before and after compression:

| Photos | Original | INT8 | Change |
|---|---|---|---|
| clean | 0.637 | 0.623 | -0.014 |
| motion blur 1 | 0.516 | 0.482 | -0.035 |
| motion blur 2 | 0.413 | 0.344 | -0.069 |
| motion blur 3 | 0.226 | 0.177 | -0.049 |
| glare 1 | 0.627 | 0.613 | -0.014 |
| glare 2 | 0.609 | 0.583 | -0.026 |
| glare 3 | 0.507 | 0.459 | -0.048 |
| low light 1 | 0.619 | 0.599 | -0.020 |
| low light 2 | 0.468 | 0.449 | -0.018 |
| low light 3 | 0.135 | 0.127 | -0.009 |

- **ONNX without compression loses nothing.** On clean test photos it scores 0.637, the same as PyTorch.
- **Clean photos and low light:** INT8 loses 0.02 or less.
- **Blur and strong glare:** INT8 loses more, up to 0.069. It still scores far above the uncompressed
  baseline model, for example 0.344 against 0.094 on level 2 motion blur.

To repeat it (the choices above were made on validation photos, which `--split val` scores):

```powershell
uv run rde evaluate weights\road-damage-robust-int8.onnx results\robust-int8_test.json --split test
```

```powershell
uv run rde compare results\robust_test.json results\robust-int8_test.json
```
