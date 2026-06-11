import os
import time
import base64
import io

import requests
import torch
import numpy as np
from PIL import Image


class FluxKlein9B:
    CATEGORY = "BFL"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "generate"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt":           ("STRING", {"multiline": True, "default": ""}),
                "width":            ("INT",    {"default": 1024, "min": 256, "max": 4096, "step": 32}),
                "height":           ("INT",    {"default": 1024, "min": 256, "max": 4096, "step": 32}),
                "api_key":          ("STRING", {"default": ""}),
                "safety_tolerance": ("INT",    {"default": 6, "min": 0, "max": 6}),
                "output_format":    (["jpeg", "png", "webp"],),
            },
            "optional": {
                "seed":             ("INT",   {"default": -1, "min": -1, "max": 2**32 - 1}),
                "finetune_id":      ("STRING", {"default": ""}),
                "finetune_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "image_1": ("IMAGE",),
                "image_2": ("IMAGE",),
                "image_3": ("IMAGE",),
                "image_4": ("IMAGE",),
            }
        }

    def _to_base64(self, tensor):
        img_np = (tensor[0].cpu().numpy() * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_np)
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def generate(self, prompt, width, height, api_key, safety_tolerance, output_format,
                 seed=-1, finetune_id="", finetune_strength=1.0,
                 image_1=None, image_2=None, image_3=None, image_4=None):

        resolved_key = api_key.strip() or os.environ.get("BFL_API_KEY", "")
        if not resolved_key:
            raise ValueError("BFL API key not provided. Set it in the node or via the BFL_API_KEY environment variable.")

        headers = {
            "accept": "application/json",
            "x-key": resolved_key,
            "Content-Type": "application/json",
        }

        body = {
            "prompt": prompt,
            "width": width,
            "height": height,
            "safety_tolerance": safety_tolerance,
            "output_format": output_format,
        }

        if seed >= 0:
            body["seed"] = seed

        use_lora = finetune_id.strip() != ""
        if use_lora:
            body["finetune_id"] = finetune_id.strip()
            body["finetune_strength"] = finetune_strength

        input_images = [image_1, image_2, image_3, image_4]
        api_keys     = ["input_image", "input_image_2", "input_image_3", "input_image_4"]
        for img, field in zip(input_images, api_keys):
            if img is not None:
                body[field] = self._to_base64(img)

        endpoint = "flux-2-klein-9b-finetuned" if use_lora else "flux-2-klein-9b"
        resp = requests.post(
            f"https://api.bfl.ai/v1/{endpoint}",
            headers=headers,
            json=body,
        )
        if not resp.ok:
            raise RuntimeError(f"BFL API error {resp.status_code}: {resp.text}")
        polling_url = resp.json()["polling_url"]

        for _ in range(300):
            time.sleep(1.0)
            result = requests.get(
                polling_url,
                headers={"accept": "application/json", "x-key": resolved_key},
            ).json()

            status = result["status"]
            if status == "Ready":
                image_url = result["result"]["sample"]
                break
            if status in ("Error", "Failed", "Request Moderated", "Content Moderated", "Task not found"):
                raise RuntimeError(f"BFL generation failed with status: {status}")
        else:
            raise TimeoutError("BFL generation timed out after 5 minutes.")

        img_bytes = requests.get(image_url).content
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img_np = np.array(pil_img).astype(np.float32) / 255.0
        tensor = torch.from_numpy(img_np).unsqueeze(0)  # [1, H, W, 3]

        return (tensor,)
