"""The plain DFloat11 workflow under NVIDIA's compute-sanitizer: load an official release
with the installed dfloat11 (DFloat11Model.from_pretrained, nothing patched) and run one
forward pass, which decodes every compressed unit once with the official kernel.

Run with torch's allocator pool off, so each tensor is its own cudaMalloc and memcheck
sees where each buffer ends:

    PYTORCH_NO_CUDA_MEMORY_CACHING=1 compute-sanitizer --tool memcheck --print-limit 10000 \\
        python sanitizer_plain.py --repo DFloat11/Qwen3-4B-DF11

Which dfloat11 runs is whichever `import dfloat11` finds (PYTHONPATH): the release 0.5.0,
or a branch with the gaps padding.
"""
import argparse, json

import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="DFloat11/Qwen3-4B-DF11")
    a = ap.parse_args()
    import dfloat11, transformers
    from dfloat11 import DFloat11Model
    model = DFloat11Model.from_pretrained(a.repo, device="cuda")
    units = sum(1 for _, m in model.named_modules() if hasattr(m, "encoded_exponent"))
    padded = [m.gaps.numel() for _, m in model.named_modules() if hasattr(m, "gaps")]
    with torch.no_grad():
        model(torch.tensor([[1, 2, 3]], device="cuda"))
    torch.cuda.synchronize()
    print(json.dumps({"repo": a.repo, "dfloat11": dfloat11.__file__, "transformers": transformers.__version__,
                      "units": units, "gaps_sizes_sample": padded[:3], "forward": "done"}))


if __name__ == "__main__":
    main()
