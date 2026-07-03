import os
import pickle

class Model:
    def __init__(self):
        model_path = os.path.join('myapp', 'model.pkl')
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)

        self.mapping_dict = {}
        # Вместо длинного абсолютного пути используйте относительный:
        mapping_path = "emnist-balanced-mapping.txt"
        if os.path.exists(mapping_path):
            with open(mapping_path, 'r') as f:
                for line in f:
                    if line.strip():
                        label, ascii_code = map(int, line.split())
                        self.mapping_dict[label] = chr(ascii_code)


    def predict(self, x):
        '''
        Parameters
        ----------
        x : np.ndarray
            Входное изображение -- массив размера (28, 28)
        Returns
        -------
        pred : str
            Символ-предсказание 
        '''
        # your code here
        x_flat = x.reshape(1, -1)

        x_norm = x_flat.astype('float32') / 255.0

        pred_label = self.model.predict(x_norm)[0]

        pred_char = self.mapping_dict.get(pred_label, "?")

        return pred_char