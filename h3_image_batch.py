"""Several MiniMax H3 Image pictures per prompt.

ComfyUI's MiniMax H3 Image model takes one picture per call and stops with "MiniMax H3 supports batch size 1" when the
latent holds more. The samplers already give every picture of a batch its own noise, so this runs the model once per
picture and joins the results. A single picture goes straight to ComfyUI's own code.
"""

from __future__ import annotations

import torch

_MARK = "_secourses_batch"


def install() -> None:
    try:
        from comfy.ldm.minimax.model import MiniMaxH3ImageModel
    except ImportError:  # a ComfyUI from before MiniMax H3 Image
        return
    original = MiniMaxH3ImageModel.forward
    if getattr(original, _MARK, False):
        return

    def forward(self, x, timestep, context, *args, **kwargs):
        count = x.shape[0]
        if count == 1:
            return original(self, x, timestep, context, *args, **kwargs)

        def one(tensor, index):
            return tensor[index:index + 1] if tensor.shape[0] == count else tensor

        return torch.cat([original(self, x[i:i + 1], one(timestep, i), one(context, i), *args, **kwargs) for i in range(count)])

    setattr(forward, _MARK, True)
    MiniMaxH3ImageModel.forward = forward
