"""Test nodes for ComfyUI (WeightLab, 2026-10-26), next to mingyi456/ComfyUI-DFloat11-Extended:

- WeightLabBF16Loader: a BF16 diffusion model loaded the way Extended's DFloat11ModelLoader builds its model
  (model_config_from_unet, set_inference_dtype(bfloat16, bfloat16), get_model), with the BF16 weights. ComfyUI's own
  UNETLoader picks another compute dtype on GPUs without native BF16 (compute capability below 8.0), so its images
  are not the reference for a DF11 model there; this loader's are.
- WeightLabDFloat11Loader: Extended's DFloat11ModelLoaderAdvanced with the decoder of the WeightLab/dfloat11 clone
  chosen first ("official" decode.ptx or "v2"); an idx8 file (clone branch idx8) decodes with the idx8 kernel
  whatever the choice.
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
        cfg = comfy.model_detection.model_config_from_unet(sd, "")
        assert cfg is not None, "unable to detect the model type"
        cfg.set_inference_dtype(torch.bfloat16, torch.bfloat16)
        model = cfg.get_model(sd, "")
        model = model.to(comfy.model_management.unet_offload_device())
        model.load_model_weights(sd, "")
        return (comfy.model_patcher.ModelPatcher(model, load_device=comfy.model_management.get_torch_device(),
                                                 offload_device=comfy.model_management.unet_offload_device()),)


class WeightLabDFloat11Loader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "dfloat11_model_name": (folder_paths.get_filename_list("diffusion_models"),),
            "decoder": (["v2", "official"],),
            "cpu_offload": ("BOOLEAN", {"default": False}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "WeightLab"

    def load(self, dfloat11_model_name, decoder, cpu_offload):
        import nodes
        from dfloat11 import dfloat11 as dfl
        dfl.set_decoder(decoder)
        print(f"[weightlab] dfloat11 decoder {dfl.get_decoder()}, package {dfl.__file__.rsplit('/', 3)[-3]}", flush=True)
        return nodes.NODE_CLASS_MAPPINGS["DFloat11ModelLoaderAdvanced"]().load_dfloat11_model_advanced(
            dfloat11_model_name, cpu_offload, 0, True, "custom_ops")


NODE_CLASS_MAPPINGS = {"WeightLabBF16Loader": WeightLabBF16Loader, "WeightLabDFloat11Loader": WeightLabDFloat11Loader}
