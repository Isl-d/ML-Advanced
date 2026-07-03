# your code here
import os
import torch
from myapp.prepare_model import CNN

class Model:
    def __init__(self):
        model_path = os.path.join('myapp', 'model.ckpt')
        self.model = CNN(47)
        self.model.load_state_dict(torch.load(model_path))
        self.model.eval()

        self.mapping_dict = {}
        mapping_path = "emnist-balanced-mapping.txt"
        if os.path.exists(mapping_path):
            with open(mapping_path) as f:
                for line in f:
                    if line.strip():
                        label, ascii_code = map(int, line.split())
                        self.mapping_dict[label] = chr(ascii_code)

    def predict(self, x):
        # EMNIST images are stored transposed relative to natural drawing
        # orientation, so transpose the incoming drawing to match training data.
        x = x.t()
        x_image = x.reshape(1, 1, 28, 28).to(torch.float32)

        # Match the training transform: ToTensor() -> [0, 1], then
        # Normalize([0.5], [0.5]) -> [-1, 1]. Skipping this makes the background
        # 0 instead of -1, collapsing every prediction to the same class.
        x_norm = (x_image / 255.0 - 0.5) / 0.5

        with torch.no_grad():
            output = self.model(x_norm)

        pred_label = output.argmax(dim=1).item()
        pred_char = self.mapping_dict.get(pred_label, "?")

        return pred_char