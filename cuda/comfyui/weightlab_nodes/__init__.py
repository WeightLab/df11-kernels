"""Test nodes for ComfyUI (WeightLab, 2026-10-26), next to mingyi456/ComfyUI-DFloat11-Extended:

- WeightLabBF16Loader: a BF16 diffusion model loaded the way Extended's DFloat11ModelLoader builds its model
  (model_config_from_unet, set_inference_dtype(bfloat16, bfloat16), get_model), with the BF16 weights. ComfyUI's own
  UNETLoader picks another compute dtype on GPUs without native BF16 (compute capability below 8.0), so its images
  are not the reference for a DF11 model there; this loader's are. The checkpoint's key prefix, if any, is removed
  first, as ComfyUI's loader does (added 2026-10-26 for Anima, whose keys start with "net."; Lumina's have none).
  Weights are placed as ComfyUI's loader places them (2026-10-27, after run 10a failed for Anima under dynamic VRAM).
- WeightLabDFloat11Loader: Extended's DFloat11ModelLoaderAdvanced with the decoder of the WeightLab/dfloat11 clone
  (now dfloat11-weightlab) chosen first ("official" decode.ptx or "v2"); an idx8 file (clone branch idx8, since merged)
  decodes with the idx8 kernel
  whatever the choice. pin_memory (with cpu_offload; added 2026-10-26 after run 3b) is the node's own option: under
  WSL2 pinning fails and CUDA reports it as "out of memory". cpu_offload_blocks (added 2026-10-27) is passed through:
  with cpu_offload, only that many units are offloaded (0: all); -1 (auto, added 2026-10-27 after run 8) chooses it
  at each load from ComfyUI's own budget (below).

Device guard (added 2026-10-26 after run 2's illegal memory access, a diagnostic): the clone's `_decode_unit` is
wrapped so that each call logs, once per unit, the devices of the unit's tensors, and raises before the launch when
one of them is not on a CUDA device (the kernels would be given host pointers). The decoding itself is unchanged.

Memory log (added 2026-10-27 for run 8, a diagnostic): the DF11 model patcher's partially_load and load are wrapped to
log, in bytes, the budget ComfyUI passes, the model size it compares it with, the free memory, whether the load is
full, and afterwards how many units have their tables on a CUDA device; the node logs the model's size split into
the streams of the units kept whole, the rest of the units, and the other weights. Nothing is changed.

Auto split (cpu_offload_blocks -1, added 2026-10-27; mechanism measured in df11-kernels run 8,
results/gtx1050ti_comfyui/SESSION.md): ComfyUI moves the DF11 model to the GPU only by a full load, which it makes
when the budget it passes to partially_load (free memory less its inference reserve) exceeds model_size; otherwise
Extended's partial load leaves every unit on the CPU. The model is loaded with every unit offloaded; before each load
of an unloaded model, the units are made whole (streams kept as buffers, moved to the GPU) in module order while
model_size stays below that budget less the part of the clone's decode buffer not yet allocated on the device (it is
allocated after the check, and kept: run 8's second prompt had that much less free memory); the others are offloaded.
The node's patcher first reports the size with every unit whole, since ComfyUI frees memory (unloads the text
encoder) for the size it is told before the load (run 8: the budget was 1,668,927,755 bytes at N = 18 and
2,206,282,507 at N = 12 and 6); the patcher that is loaded then reports the size of its split. A patcher reloaded
later asks for that smaller size and may get a smaller budget and fewer whole units, never a split that does not fit.
"""
import comfy.model_detection
import comfy.model_management
import comfy.model_patcher
import comfy.utils
import folder_paths
import torch


class WeightLabBF16Loader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"unet_name": (folder_paths.get_filename_list("diffusion_models"),)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "WeightLab"

    def load(self, unet_name):
        path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        sd = comfy.utils.load_torch_file(path)
        # the checkpoint's key prefix ("net." for Anima), removed as comfy.sd.load_diffusion_model_state_dict does
        prefix = comfy.model_detection.unet_prefix_from_state_dict(sd)
        stripped = comfy.utils.state_dict_prefix_replace(dict(sd), {prefix: ""}, filter_keys=True)
        sd = stripped or sd                   # no key had it (Lumina: the fallback "model."): kept as it is
        cfg = comfy.model_detection.model_config_from_unet(sd, "")
        assert cfg is not None, "unable to detect the model type"
        cfg.set_inference_dtype(torch.bfloat16, torch.bfloat16)
        model = cfg.get_model(sd, "")
        # as comfy.sd.load_diffusion_model_state_dict (2026-10-27, run 10a): no .to() to a CPU offload device, and
        # weights assigned when the model was built on the meta device (Anima under dynamic VRAM; .to() then raised
        # "Cannot copy out of meta tensor"); a weight still on meta afterwards is an error, not a silent gap
        offload = comfy.model_management.unet_offload_device()
        if not comfy.model_management.is_device_cpu(offload):
            model = model.to(offload)
        model.load_model_weights(sd, "", assign=any(t.is_meta for t in model.parameters()))
        meta = [k for k, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
        if meta:
            raise RuntimeError(f"[weightlab] {len(meta)} weights not loaded (still on the meta device): {meta[:5]}")
        return (comfy.model_patcher.ModelPatcher(model, load_device=comfy.model_management.get_torch_device(),
                                                 offload_device=comfy.model_management.unet_offload_device()),)


def _guard(dfl):
    if getattr(dfl._decode_unit, "_weightlab_guard", False):
        return
    inner, seen = dfl._decode_unit, set()

    def decode_unit(module, *args):
        fields = ("luts", "encoded_exponent", "sign_mantissa", "output_positions", "gaps", "idx8_lengths")
        devices = {k: str(getattr(module, k).device) for k in fields if isinstance(getattr(module, k, None), torch.Tensor)}
        off = sorted(getattr(module, "offloaded_tensors", {}))
        if id(module) not in seen:
            seen.add(id(module))
            print(f"[weightlab] unit {len(seen)}: {devices} offloaded {off}", flush=True)
        # an offloaded tensor is copied to the luts' device by _decode_unit itself
        bad = {k: d for k, d in devices.items() if not d.startswith("cuda") and k not in off}
        if bad or not devices.get("luts", "").startswith("cuda"):
            raise RuntimeError(f"[weightlab] DFloat11 unit not on a CUDA device: {devices}, offloaded {off}")
        return inner(module, *args)

    decode_unit._weightlab_guard = True
    dfl._decode_unit = decode_unit


def _units(model):
    return [m for m in model.modules() if isinstance(getattr(m, "luts", None), torch.Tensor)]


STREAMS = ("encoded_exponent", "sign_mantissa")   # the tensors a DF11 or idx8 unit offloads (the clone's names)


def _stream_bytes(u):
    src = getattr(u, "offloaded_tensors", None) or {k: getattr(u, k) for k in STREAMS}
    return sum(src[k].nbytes for k in STREAMS)


def _set_whole(u, whole):
    off = getattr(u, "offloaded_tensors", None)
    if whole and off:
        for k in STREAMS:
            u.register_buffer(k, off[k])
        del u.offloaded_tensors
    elif not whole and not off:
        u.offloaded_tensors = {k: getattr(u, k).to("cpu") for k in STREAMS}
        for k in STREAMS:
            delattr(u, k)


def _decode_buffer_missing(units, device):
    """Bytes of the clone's shared decode buffer still to be allocated on device for the largest unit."""
    from dfloat11 import dfloat11 as dfl
    need = 2 * max((u.sign_mantissa if not getattr(u, "offloaded_tensors", None) else u.offloaded_tensors["sign_mantissa"]).numel()
                   for u in units)
    held = next((t.nbytes for d, t in dfl.TensorManager._tensors.items() if d == torch.device(device)), 0)
    return max(0, need - held)


def _whole_size(model):
    """model_size with every unit whole."""
    return comfy.model_management.module_size(model) + sum(_stream_bytes(u) for u in _units(model)
                                                          if getattr(u, "offloaded_tensors", None))


def _auto_split(patcher, device_to, budget):
    """Makes units whole, in module order, while model_size stays below budget less the missing decode buffer."""
    units = _units(patcher.model)
    reserve = _decode_buffer_missing(units, device_to)
    size = comfy.model_management.module_size(patcher.model) - sum(_stream_bytes(u) for u in units
                                                                  if not getattr(u, "offloaded_tensors", None))
    whole = []
    for u in units:
        if size + _stream_bytes(u) < budget - reserve:
            size += _stream_bytes(u)
            whole.append(u)
    for u in units:
        _set_whole(u, u in whole)
    patcher.size = comfy.model_management.module_size(patcher.model)
    print(f"[weightlab] auto: budget {int(budget)} reserve {reserve}: {len(whole)} of {len(units)} units whole, "
          f"model_size {patcher.size}", flush=True)


def _memlog(cls):
    if getattr(cls, "_weightlab_memlog", False):
        return
    partially_load, load = cls.partially_load, cls.load

    def partially_load_logged(self, device_to, extra_memory=0, force_patch_weights=False):
        if getattr(self.model, "_weightlab_auto", False) and self.model.model_loaded_weight_memory == 0:
            _auto_split(self, device_to, extra_memory)
        print(f"[weightlab] mem partially_load: extra {int(extra_memory)} used {self.model.model_loaded_weight_memory} "
              f"model_size {self.model_size()} lowvram {self.model.model_lowvram} "
              f"free {comfy.model_management.get_free_memory(device_to)}", flush=True)
        return partially_load(self, device_to, extra_memory, force_patch_weights=force_patch_weights)

    def load_logged(self, device_to=None, lowvram_model_memory=0, force_patch_weights=False, full_load=False):
        print(f"[weightlab] mem load: lowvram_model_memory {int(lowvram_model_memory)} full_load {full_load}", flush=True)
        out = load(self, device_to, lowvram_model_memory, force_patch_weights=force_patch_weights, full_load=full_load)
        units = _units(self.model)
        print(f"[weightlab] mem after load: {sum(u.luts.device.type == 'cuda' for u in units)} of {len(units)} units' "
              f"tables on cuda, loaded {self.model.model_loaded_weight_memory}", flush=True)
        return out

    cls.partially_load, cls.load, cls._weightlab_memlog = partially_load_logged, load_logged, True


def _size_split(model):
    units = _units(model)
    whole = [u for u in units if not getattr(u, "offloaded_tensors", None)]
    streams = sum(getattr(u, k).nbytes for u in whole for k in ("encoded_exponent", "sign_mantissa"))
    total = comfy.model_management.module_size(model)
    rest = sum(comfy.model_management.module_size(u) for u in units) - streams
    print(f"[weightlab] mem size: model {total} = whole-unit streams {streams} ({len(whole)} of {len(units)} units whole)"
          f" + the rest of the unit modules {rest} + other weights {total - streams - rest}", flush=True)


class WeightLabDFloat11Loader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "dfloat11_model_name": (folder_paths.get_filename_list("diffusion_models"),),
            "decoder": (["v2", "official"],),
            "cpu_offload": ("BOOLEAN", {"default": False}),
            "pin_memory": ("BOOLEAN", {"default": True}),
            "cpu_offload_blocks": ("INT", {"default": 0, "min": -1, "max": 999}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "WeightLab"

    def load(self, dfloat11_model_name, decoder, cpu_offload, pin_memory=True, cpu_offload_blocks=0):
        import nodes
        from dfloat11 import dfloat11 as dfl
        dfl.set_decoder(decoder)
        _guard(dfl)
        print(f"[weightlab] dfloat11 decoder {dfl.get_decoder()}, package {dfl.__file__.rsplit('/', 3)[-3]}", flush=True)
        auto = cpu_offload_blocks == -1
        if auto and not cpu_offload:
            raise ValueError("cpu_offload_blocks -1 (auto) needs cpu_offload")
        out = nodes.NODE_CLASS_MAPPINGS["DFloat11ModelLoaderAdvanced"]().load_dfloat11_model_advanced(
            dfloat11_model_name, cpu_offload, 0 if auto else cpu_offload_blocks, pin_memory, "custom_ops")
        out[0].model._weightlab_auto = auto
        if auto:
            out[0].size = _whole_size(out[0].model)
        _memlog(type(out[0]))
        _size_split(out[0].model)
        return out


NODE_CLASS_MAPPINGS = {"WeightLabBF16Loader": WeightLabBF16Loader, "WeightLabDFloat11Loader": WeightLabDFloat11Loader}
