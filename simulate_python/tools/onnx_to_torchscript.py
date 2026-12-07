"""Convert an exported ONNX policy (e.g. unitree_rl_lab policy.onnx) to TorchScript and verify it.

  pip install onnx onnx2torch onnxruntime
  python tools/onnx_to_torchscript.py policies/g1_29dof/velocity/v0/exported/policy.onnx

Writes policy.pt next to the input and checks that both give the same actions on random inputs.
Only needed once; rl_policy_sim.py can also run the .onnx directly through onnxruntime.
"""
import argparse
import os
import warnings

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx2torch import convert


def main():
    p = argparse.ArgumentParser()
    p.add_argument("onnx_path")
    p.add_argument("--out", help="output .pt (default: same name next to the input)")
    p.add_argument("--tol", type=float, default=1e-4, help="max allowed abs difference")
    args = p.parse_args()
    out = args.out or os.path.splitext(args.onnx_path)[0] + ".pt"

    sess = ort.InferenceSession(args.onnx_path, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    n_obs = int(inp.shape[-1])
    net = convert(onnx.load(args.onnx_path)).eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        scripted = torch.jit.trace(net, torch.zeros(1, n_obs))
    scripted.save(out)

    x = np.random.default_rng(0).standard_normal((64, n_obs)).astype(np.float32)
    ref = np.concatenate([sess.run(None, {inp.name: x[i:i + 1]})[0] for i in range(len(x))])
    with torch.inference_mode():
        got = np.concatenate([scripted(torch.from_numpy(x[i:i + 1])).numpy() for i in range(len(x))])
    diff = float(np.abs(got - ref).max())
    print(f"{out}: input {inp.name}{inp.shape} -> {got.shape[-1]} actions, max abs diff vs onnxruntime = {diff:.2e}")
    if diff > args.tol:
        raise SystemExit(f"FAIL: difference {diff} exceeds tolerance {args.tol}")


if __name__ == "__main__":
    main()
