"""What decoding the experts costs per generated token, two ways, with the official DFloat11
kernel (decode.ptx of the installed dfloat11), on Qwen3-30B-A3B (48 layers, 128 experts):

- routed (the fix branch): one unit per expert; a token uses 8 experts per layer, so a
  step decodes 8 units in each of the 48 layers (experts 0-7 here: the units are the
  same size, so which 8 does not change the time);
- all experts (mingyi456's suggestion): one unit per layer holding all 128 experts,
  ordered so that the decoded buffer is exactly the memory of transformers 5's fused
  parameters (gate_up_proj then down_proj); a step decodes 48 units, one launch each.

Correctness first: layer 0's all-experts unit, decoded, must equal the fused parameters
transformers itself holds (SHA-256 recorded by moe_e2e.py --mode bf16) and the per-expert
units decoded and laid out the same way.

    python -P moe_decode_cost.py --per-expert DIR --per-layer DIR --control bf16.json --out X.json
"""
import argparse, hashlib, json, math, os, statistics

import numpy as np
import torch
from safetensors.torch import load_file

TPB, BPT = 512, 8


class Kernel:
    def __init__(self):
        import cupy as cp
        import dfloat11
        self.cp = cp
        self.fn = cp.RawModule(path=os.path.join(os.path.dirname(dfloat11.__file__), "decode.ptx")).get_function("decode")

    def decode(self, u, out):
        n_bytes, n = u["encoded_exponent"].numel(), u["sign_mantissa"].numel()
        self.fn((math.ceil(n_bytes / (TPB * BPT)),), (TPB,),
                (np.uint64(u["luts"].data_ptr()), np.uint64(u["encoded_exponent"].data_ptr()),
                 np.uint64(u["sign_mantissa"].data_ptr()), np.uint64(u["output_positions"].data_ptr()),
                 np.uint64(u["gaps"].data_ptr()), np.uint64(out.data_ptr()),
                 np.uint32(u["luts"].shape[0]), np.uint32(n_bytes), np.uint32(n)), shared_mem=u["shared"])
        return n


def load_unit(directory, name):
    path = os.path.join(directory, name.replace(".", "_") + ".safetensors")
    t = load_file(path)
    u = {k.rsplit(".", 1)[1]: v for k, v in t.items() if k.startswith(name + ".") and k.count(".") == name.count(".") + 1}
    missing = [k for k in ("luts", "encoded_exponent", "sign_mantissa", "output_positions", "gaps") if k not in u]
    if missing:
        raise SystemExit(f"{path}: missing {missing}")
    op = u["output_positions"].view(torch.int32).numpy().astype(np.int64)
    u["shared"] = TPB * 4 + 4 + int((op[1:] - op[:-1]).max()) * 2
    # gaps padded by 8 bytes, as the fixed loader does (the unpadded read is pr43's other finding)
    u["gaps"] = torch.cat([u["gaps"], u["gaps"].new_zeros(8)])
    return {k: (v.cuda() if isinstance(v, torch.Tensor) else v) for k, v in u.items()}


def sha(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def timed(fn, repeat):
    times = []
    for _ in range(repeat):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    return statistics.median(times), times


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-expert", required=True)
    ap.add_argument("--per-layer", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--layers", type=int, default=48)
    ap.add_argument("--experts", type=int, default=128)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    k = Kernel()
    ctrl = json.load(open(a.control))["layer0_fused"]
    gu, dn = ctrl["gate_up_proj"], ctrl["down_proj"]
    n_gu, n_dn = math.prod(gu["shape"]), math.prod(dn["shape"])

    # Correctness, layer 0.
    lay = load_unit(a.per_layer, "model.layers.0.mlp.experts")
    buf = torch.empty(lay["sign_mantissa"].numel(), dtype=torch.bfloat16, device="cuda")
    k.decode(lay, buf); torch.cuda.synchronize()
    ok_gu = sha(buf[:n_gu].view(gu["shape"])) == gu["sha256"]
    ok_dn = sha(buf[n_gu:n_gu + n_dn].view(dn["shape"])) == dn["sha256"]
    parts_gu, parts_dn = [], []
    for e in range(a.experts):
        u = load_unit(a.per_expert, f"model.layers.0.mlp.experts.{e}")
        o = torch.empty(u["sign_mantissa"].numel(), dtype=torch.bfloat16, device="cuda")
        k.decode(u, o)
        third = o.numel() // 3                           # gate, up, down: equal sizes in Qwen3-MoE
        parts_gu.append(o[:2 * third]); parts_dn.append(o[2 * third:])
    torch.cuda.synchronize()
    per_expert_same = torch.equal(torch.cat(parts_gu + parts_dn).view(torch.int16), buf.view(torch.int16))
    del parts_gu, parts_dn

    # Cost per generation step: routed (8 expert units in each layer) and all experts (one
    # unit per layer). Units are loaded to the GPU first; only the decode is timed.
    routed_units = [load_unit(a.per_expert, f"model.layers.{i}.mlp.experts.{e}")
                    for i in range(a.layers) for e in range(a.topk)]
    out_e = torch.empty(routed_units[0]["sign_mantissa"].numel(), dtype=torch.bfloat16, device="cuda")
    routed_ms, routed_all = timed(lambda: [k.decode(u, out_e) for u in routed_units], a.repeat)
    routed_weights = sum(u["sign_mantissa"].numel() for u in routed_units)
    del routed_units
    torch.cuda.empty_cache()
    all_ms_layers, all_weights = [], 0
    for i in range(a.layers):                            # one layer resident at a time (memory)
        u = load_unit(a.per_layer, f"model.layers.{i}.mlp.experts")
        out_l = torch.empty(u["sign_mantissa"].numel(), dtype=torch.bfloat16, device="cuda")
        ms, _ = timed(lambda: k.decode(u, out_l), a.repeat)
        all_ms_layers.append(ms); all_weights += u["sign_mantissa"].numel()
        del u, out_l
    all_ms = sum(all_ms_layers)
    r = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
         "layer0_all_experts_unit_equals_transformers_fused": {"gate_up_proj": ok_gu, "down_proj": ok_dn},
         "layer0_per_expert_units_equal_all_experts_unit": per_expert_same,
         "routed_ms_per_step": routed_ms, "routed_ms_runs": routed_all, "routed_weights_per_step": routed_weights,
         "all_experts_ms_per_step": all_ms, "all_experts_weights_per_step": all_weights,
         "all_over_routed": all_ms / routed_ms,
         "note": "decode only, official kernel, units already on the GPU; median of repeats"}
    print(json.dumps(r, indent=1))
    json.dump(r, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
