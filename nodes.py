import torch.nn.functional as F
import torch


class AlphaComposite:
    CATEGORY = "Detail Stitch"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    FUNCTION = "composite"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "background":   ("IMAGE",),
                "foreground":   ("IMAGE",),
                "bg_offset_x":  ("INT",   {"default": 0,   "min": -8192, "max": 8192, "step": 1}),
                "bg_offset_y":  ("INT",   {"default": 0,   "min": -8192, "max": 8192, "step": 1}),
                "bg_blur":      ("FLOAT", {"default": 0.0, "min": 0.0,   "max": 200.0, "step": 0.5}),
                "bg_opacity":   ("FLOAT", {"default": 1.0, "min": 0.0,   "max": 1.0,  "step": 0.01}),
                "fg_offset_x":  ("INT",   {"default": 0,   "min": -8192, "max": 8192, "step": 1}),
                "fg_offset_y":  ("INT",   {"default": 0,   "min": -8192, "max": 8192, "step": 1}),
                "fg_scale":     ("FLOAT", {"default": 1.0, "min": 0.0,   "max": 10.0, "step": 0.01}),
                "fg_blur":      ("FLOAT", {"default": 0.0, "min": 0.0,   "max": 200.0, "step": 0.5}),
                "fg_opacity":   ("FLOAT", {"default": 1.0, "min": 0.0,   "max": 1.0,  "step": 0.01}),
            },
            "optional": {
                "background_mask": ("MASK",),
                "foreground_mask": ("MASK",),
            }
        }

    def _apply_blur(self, rgb, alpha, sigma):
        """Separable Gaussian blur applied to both RGB and alpha."""
        if sigma <= 0:
            return rgb, alpha

        # kernel size: 3*sigma each side, always odd
        ks  = 2 * int(3.0 * sigma + 0.5) + 1
        pad = ks // 2

        kernel = torch.arange(ks, device=rgb.device, dtype=rgb.dtype) - pad
        kernel = torch.exp(-0.5 * (kernel / sigma) ** 2)
        kernel = kernel / kernel.sum()

        B, H, W, C = rgb.shape

        # RGB — depthwise separable: [B,C,H,W]
        x    = rgb.permute(0, 3, 1, 2)
        k_h  = kernel.view(1, 1, 1, ks).expand(C, -1, -1, -1)
        k_v  = kernel.view(1, 1, ks, 1).expand(C, -1, -1, -1)
        x    = F.pad(x, (pad, pad, 0,   0  ), mode='reflect')
        x    = F.conv2d(x, k_h, groups=C)
        x    = F.pad(x, (0,   0,   pad, pad), mode='reflect')
        x    = F.conv2d(x, k_v, groups=C)
        rgb  = x.permute(0, 2, 3, 1)

        # Alpha — same passes on single channel
        a     = alpha.unsqueeze(1)
        k_h1  = kernel.view(1, 1, 1, ks)
        k_v1  = kernel.view(1, 1, ks, 1)
        a     = F.pad(a, (pad, pad, 0,   0  ), mode='reflect')
        a     = F.conv2d(a, k_h1)
        a     = F.pad(a, (0,   0,   pad, pad), mode='reflect')
        a     = F.conv2d(a, k_v1)
        alpha = a.squeeze(1)

        return rgb, alpha

    def _place_on_canvas(self, rgb, alpha, offset_x, offset_y, H, W):
        """Copy an image onto a transparent canvas of size [B,H,W] with the given offset."""
        B, iH, iW, _ = rgb.shape
        canvas_rgb   = torch.zeros(B, H, W, 3, device=rgb.device,   dtype=rgb.dtype)
        canvas_alpha = torch.zeros(B, H, W,    device=alpha.device, dtype=alpha.dtype)

        src_x1 = max(0, -offset_x);       src_y1 = max(0, -offset_y)
        src_x2 = min(iW, W - offset_x);   src_y2 = min(iH, H - offset_y)
        dst_x1 = max(0, offset_x);        dst_y1 = max(0, offset_y)
        dst_x2 = dst_x1 + (src_x2 - src_x1)
        dst_y2 = dst_y1 + (src_y2 - src_y1)

        if src_x2 > src_x1 and src_y2 > src_y1:
            canvas_rgb  [:, dst_y1:dst_y2, dst_x1:dst_x2, :] = rgb  [:, src_y1:src_y2, src_x1:src_x2, :]
            canvas_alpha[:, dst_y1:dst_y2, dst_x1:dst_x2]    = alpha[:, src_y1:src_y2, src_x1:src_x2]

        return canvas_rgb, canvas_alpha

    def composite(self, background, foreground,
                  bg_offset_x, bg_offset_y, bg_blur, bg_opacity,
                  fg_offset_x, fg_offset_y, fg_scale, fg_blur, fg_opacity,
                  background_mask=None, foreground_mask=None):
        # Split RGBA into RGB + alpha if 4 channels
        if background.shape[-1] == 4:
            bg_rgb, bg_alpha = background[..., :3], background[..., 3]
        else:
            bg_rgb, bg_alpha = background, None

        if foreground.shape[-1] == 4:
            fg_rgb, fg_alpha = foreground[..., :3], foreground[..., 3]
        else:
            fg_rgb, fg_alpha = foreground, None

        if background_mask is not None:
            bg_alpha = background_mask
        if foreground_mask is not None:
            fg_alpha = foreground_mask

        B, H, W, _ = bg_rgb.shape

        if bg_alpha is None:
            bg_alpha = torch.ones(B, H, W, device=bg_rgb.device, dtype=bg_rgb.dtype)
        if fg_alpha is None:
            fg_alpha = torch.ones(B, H, W, device=fg_rgb.device, dtype=fg_rgb.dtype)

        if bg_alpha.dim() == 2:
            bg_alpha = bg_alpha.unsqueeze(0)
        if fg_alpha.dim() == 2:
            fg_alpha = fg_alpha.unsqueeze(0)

        # Scale foreground (0.0 treated as no scaling)
        if fg_scale > 0.0 and fg_scale != 1.0:
            new_h = max(1, int(fg_rgb.shape[1] * fg_scale))
            new_w = max(1, int(fg_rgb.shape[2] * fg_scale))
            fg_rgb   = F.interpolate(fg_rgb.permute(0, 3, 1, 2), size=(new_h, new_w), mode='bilinear', align_corners=False).permute(0, 2, 3, 1)
            fg_alpha = F.interpolate(fg_alpha.unsqueeze(1).float(), size=(new_h, new_w), mode='bilinear', align_corners=False).squeeze(1)

        # Blur (applied before placement so edges blur into transparency)
        bg_rgb, bg_alpha = self._apply_blur(bg_rgb, bg_alpha, bg_blur)
        fg_rgb, fg_alpha = self._apply_blur(fg_rgb, fg_alpha, fg_blur)

        bg_alpha = bg_alpha * bg_opacity
        fg_alpha = fg_alpha * fg_opacity

        # Place both images on a canvas of size [H, W] with their respective offsets
        bg_rgb, bg_alpha = self._place_on_canvas(bg_rgb, bg_alpha, bg_offset_x, bg_offset_y, H, W)
        fg_rgb, fg_alpha = self._place_on_canvas(fg_rgb, fg_alpha, fg_offset_x, fg_offset_y, H, W)

        # Porter-Duff "over": foreground over background
        a_fg = fg_alpha.unsqueeze(-1)
        a_bg = bg_alpha.unsqueeze(-1)

        a_out     = a_fg + a_bg * (1.0 - a_fg)
        color_out = (fg_rgb * a_fg + bg_rgb * a_bg * (1.0 - a_fg)) / a_out.clamp(min=1e-8)
        color_out = color_out.clamp(0.0, 1.0)
        a_out     = a_out.clamp(0.0, 1.0)

        rgba_out = torch.cat([color_out, a_out], dim=-1)  # [B, H, W, 4]

        return (rgba_out, a_out.squeeze(-1))

class CropWithMetadata:
    CATEGORY = "Detail Stitch"
    RETURN_TYPES = ("IMAGE", "CROP_INFO", "STRING")
    FUNCTION = "crop_with_metadata"
    RETURN_NAMES = ("Cropped Image", "Crop Metadata", "warnings")
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "x": ("INT", {"default": 0, "min": 0, "max": 8192}),
                "y": ("INT", {"default": 0, "min": 0, "max": 8192}),
                "width": ("INT", {"default": 512, "min": 1, "max": 8192, "step": 8}),
                "height": ("INT", {"default": 512, "min": 1, "max": 8192, "step": 8}),
                "padding_mode": (["pixels", "percent"],),
                "padding": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1024.0, "step": 1.0}),
            },
            "optional": {
                "mask": ("MASK",)
            }
        }
    
    def crop_with_metadata (self, image, x, y, width, height, padding_mode, padding, mask=None):
        _, img_h, img_w, _  = image.shape
        warnings = []

        if mask is not None:
            nonzero = mask[0].nonzero()
            if nonzero.numel() == 0:
                warnings.append("Mask is empty. No cropping applied.")
            else:
                y_min = int(nonzero[:, 0].min().item())
                y_max = int(nonzero[:, 0].max().item())
                x_min = int(nonzero[:, 1].min().item())
                x_max = int(nonzero[:, 1].max().item())

                bbox_w = x_max - x_min + 1
                bbox_h = y_max - y_min + 1

                if padding_mode == "pixels":
                    pad_x = int(padding)
                    pad_y = int(padding)
                else: #padding_mode == "percent"
                    pad_x = int(bbox_w * padding/100.0)
                    pad_y = int(bbox_h * padding/100.0)

                x = x_min - pad_x
                y = y_min - pad_y
                width = bbox_w + 2 * pad_x
                height = bbox_h + 2 * pad_y

        if x < 0:
            width += x
            x = 0
            warnings.append("bbox clamped: left edge out of bounds.")
        if y < 0:
            height += y
            y = 0
            warnings.append("bbox clamped: top edge out of bounds.")
        if x + width > img_w:
            width = img_w - x
            warnings.append("bbox clamped: right edge out of bounds.")
        if y + height > img_h:
            height = img_h - y
            warnings.append("bbox clamped: bottom edge out of bounds.")

        cropped_image = image[:, y:y+height, x:x+width, :]
        crop_info = {
            "x": x,
            "y": y,
            "width": width,
            "height": height,
            "original_width": img_w,
            "original_height": img_h
        }
            
        warnings_string = "\n".join(warnings)
        return (cropped_image, crop_info, warnings_string)

class PasteWithMetadata:
    CATEGORY = "Detail Stitch"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "paste_with_metadata"
    RETURN_NAMES = ("Composited Image",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "original_image": ("IMAGE",),
                "crop_image": ("IMAGE",),
                "crop_info": ("CROP_INFO",),
            },
            "optional": {
                "mask": ("MASK",),
                "exclude_mask": ("MASK",),
                "longer_edge": ("INT", {"default": 0, "min": 0, "max": 8192})
            }
        }
    
    def paste_with_metadata(self, original_image, crop_image, crop_info, mask=None, exclude_mask=None, longer_edge=0):
        x = crop_info["x"]
        y = crop_info["y"]
        width = crop_info["width"]
        height = crop_info["height"]
        original_width = crop_info["original_width"]
        original_height = crop_info["original_height"]

        original_image = original_image.clone()
        if longer_edge > 0:
            scale  = longer_edge / max(original_width, original_height)
            resize_original_image = F.interpolate(original_image.permute(0, 3, 1, 2), scale_factor=scale, mode='bilinear', align_corners=False).permute(0, 2, 3, 1)
            original_image = resize_original_image
            x = int(x * scale)
            y = int(y * scale)
            width = int(width * scale)
            height = int(height * scale)
        _, crop_h, crop_w, _ = crop_image.shape
        if crop_h != height or crop_w != width:
            crop_image_permuted = crop_image.permute(0, 3, 1, 2) 
            crop_image_resized = F.interpolate(crop_image_permuted, size=(height, width), mode='bilinear', align_corners=False)
            crop_image = crop_image_resized.permute(0, 2, 3, 1)

        if mask is not None:
            if mask.shape[1] == original_image.shape[1] and mask.shape[2] == original_image.shape[2]:
                mask = mask[:, y:y+height, x:x+width]
            if mask.shape[1] != height or mask.shape[2] != width:
                mask = mask.unsqueeze(1)
                mask = F.interpolate(mask, size=(height, width), mode='nearest')
                mask = mask.squeeze(1)
            mask_unsqueezed = mask.unsqueeze(-1)

            if exclude_mask is not None:
                if exclude_mask.shape[1] == original_image.shape[1] and exclude_mask.shape[2] == original_image.shape[2]:
                    exclude_mask = exclude_mask[:, y:y+height, x:x+width]
                if exclude_mask.shape[1] != height or exclude_mask.shape[2] != width:
                    exclude_mask = exclude_mask.unsqueeze(1)
                    exclude_mask = F.interpolate(exclude_mask, size=(height, width), mode='bilinear', align_corners=False)
                    exclude_mask = exclude_mask.squeeze(1)
                exclude_mask_unsqueezed = exclude_mask.unsqueeze(-1)
                mask_unsqueezed = mask_unsqueezed * (1 - exclude_mask_unsqueezed)
            composited_image = mask_unsqueezed * crop_image + (1 - mask_unsqueezed) * original_image[:, y:y+height, x:x+width, :]
            original_image[:, y:y+height, x:x+width, :] = composited_image
        else:
            original_image[:, y:y+height, x:x+width, :] = crop_image

        return (original_image,)