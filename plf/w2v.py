"""Frozen wav2vec 2.0 frame encoder (segmental stream front-end).
Frames are 20 ms; frame t is centred at t*0.02 + 0.0125 s (25 ms receptive field)."""
import numpy as np
import torch
import transformers

W2V_PATH = "data/models/wav2vec2-base"
W2V_HOP = 0.02


class FrozenW2V:
    def __init__(self, layer, device="cuda", path=W2V_PATH):
        self.model = transformers.Wav2Vec2Model.from_pretrained(path).eval().to(device)
        self.model.config.apply_spec_augment = False
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.layer, self.device = layer, device

    @torch.no_grad()
    def __call__(self, wav, all_layers=False):
        """wav: 1-D float32 numpy at 16 kHz -> (T, 768) float16 numpy."""
        x = torch.from_numpy(wav).float().to(self.device)
        x = (x - x.mean()) / (x.std() + 1e-7)  # wav2vec2-base feature-extractor normalisation
        if len(x) < 400:
            x = torch.nn.functional.pad(x, (0, 400 - len(x)))
        with torch.autocast("cuda", dtype=torch.float16):
            o = self.model(x[None], output_hidden_states=True)
        if all_layers:
            return [h[0].half().cpu().numpy() for h in o.hidden_states]
        return o.hidden_states[self.layer][0].half().cpu().numpy()


def w2v_frame_times(T):
    return np.arange(T) * W2V_HOP + 0.0125
