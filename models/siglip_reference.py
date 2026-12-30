"""Frozen image and text features for the CIFAR100 joint prototype space."""
from pathlib import Path

import torch
import torch.nn.functional as F


class SiglipReference:
    # This encoder never enters the MoE optimizer, RD or saved model state.
    dimension = 1152
    name = "google/siglip2-so400m-patch14-224"
    revision = "78e403963a4f6a3640d07803284752326fdf4edf"

    def __init__(self, device):
        from transformers import AutoTokenizer, SiglipModel

        local = Path("checkpoints") / self.name.split("/")[-1]
        source = local if local.is_dir() else self.name
        dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(source, revision=self.revision)
        self.encoder = SiglipModel.from_pretrained(
            source, revision=self.revision, use_safetensors=True, torch_dtype=dtype
        ).requires_grad_(False).eval()

    @torch.no_grad()
    def images(self, images):
        # Reverse the dataset's CLIP normalization, then use SigLIP's [-1, 1].
        mean = images.new_tensor((0.48145466, 0.4578275, 0.40821073))[None, :, None, None]
        std = images.new_tensor((0.26862954, 0.26130258, 0.27577711))[None, :, None, None]
        pixels = ((images * std + mean) * 2 - 1).to(self.encoder.dtype)
        vision = self.encoder.vision_model
        if next(vision.parameters()).device != images.device:
            vision.to(images.device)
        with torch.autocast(device_type=images.device.type, enabled=False):
            pair = [F.normalize(self.encoder.get_image_features(pixel_values=view).float(), dim=-1)
                    for view in (pixels, pixels.flip(-1))]
        return F.normalize(pair[0] + pair[1], dim=-1)

    @torch.no_grad()
    def text(self, names, device):
        prompts = ["a photo of a " + name.replace("_", " ").replace("-", " ") + "." for name in names]
        tokens = self.tokenizer(prompts, padding="max_length", max_length=64,
                                truncation=True, return_tensors="pt")
        self.encoder.text_model.to(device)
        features = self.encoder.get_text_features(input_ids=tokens.input_ids.to(device))
        self.encoder.text_model.cpu()
        return F.normalize(features.float(), dim=-1)
