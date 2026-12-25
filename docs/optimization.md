# Optimization

## ONNX

```powershell
uv run rde export weights\road-damage-robust.pt
```

This writes `weights\road-damage-robust.onnx`. To use it, set `model.weights` to that file in
[configs/default.yaml](../configs/default.yaml). ONNX Runtime then runs the network instead of PyTorch.

The input size is fixed at 640 x 640 and photos are processed one at a time, which suits a CPU.
