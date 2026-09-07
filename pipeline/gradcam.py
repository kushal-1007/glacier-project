"""Grad-CAM explainability for the ResNet18 glacier classifier."""

import base64
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from pipeline.preprocess import load_and_convert, RESNET_TRANSFORM

BLEND_OPACITY = 0.45


class GradCAM:
    def __init__(self, model, target_layer=None):
        self.model = model
        self.target_layer = target_layer or model.layer4[-1]
        self.activations = None
        self.gradients = None

        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, class_idx=None):
        self.model.eval()
        output = self.model(input_tensor)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        score = output[0, class_idx]
        score.backward()

        # alpha_k^c = spatial average of the gradient for feature map k
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, 512, 1, 1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, 7, 7)
        cam = F.relu(cam)

        cam = cam.squeeze().cpu().numpy()
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam, class_idx, output.softmax(dim=1)[0, class_idx].item()


def overlay_heatmap(original_img, cam):
    """Upscale cam to image size, colourize with JET, blend at 45% opacity."""
    w, h = original_img.size
    cam_resized = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
    cam_uint8 = np.uint8(255 * cam_resized)

    heatmap = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)  # BGR
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    original_arr = np.array(original_img).astype(np.float32)
    heatmap = heatmap.astype(np.float32)

    blended = (1 - BLEND_OPACITY) * original_arr + BLEND_OPACITY * heatmap
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    return blended


def generate_heatmap(model, image_path, out_path=None, class_idx=None):
    """Run Grad-CAM on one image; save + return the overlay and a base64 string."""
    original_img = load_and_convert(image_path)
    input_tensor = RESNET_TRANSFORM(original_img).unsqueeze(0)
    input_tensor.requires_grad_(False)

    cam_engine = GradCAM(model)
    cam, predicted_idx, confidence = cam_engine.generate(input_tensor, class_idx=class_idx)

    blended = overlay_heatmap(original_img, cam)
    blended_bgr = cv2.cvtColor(blended, cv2.COLOR_RGB2BGR)

    ok, buf = cv2.imencode(".jpg", blended_bgr)
    if not ok:
        raise RuntimeError(f"Failed to encode heatmap for {image_path}")

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(buf.tobytes())

    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return {
        "predicted_class_idx": predicted_idx,
        "confidence": confidence,
        "image_base64": b64,
        "saved_to": str(out_path) if out_path else None,
    }
