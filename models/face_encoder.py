import cv2
import numpy as np
from insightface.app import FaceAnalysis
from diffusers.utils import load_image
from models.utils import resize_img

MODEL_NAME = 'antelopev2'

class FaceEncoder:
    def _init_model(self):
        model = FaceAnalysis(name=MODEL_NAME, root='./checkpoints', providers=["CUDAExecutionProvider"])
        model.prepare(ctx_id=0, det_size=(640, 640))
        return model
    
    def __init__(self):
        self.model = self._init_model()
        
    def _load_image(self, image_path):
        """Load and preprocess single image"""
        image = load_image(image_path)
        return image
    
    def encode(self, image):
        # Preprocess the image
        image = resize_img(image)
        image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        cv2.imwrite('temp_face_2.jpg', image)
        
        # Run face detection and get embeddings
        faces = self.model.get(image)           
        if not faces:
            raise ValueError("No faces detected in the image.")
            
        main_face = sorted(faces, key=lambda x: (x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]
        return main_face['embedding']
    
    def get_embedding(self, image_path):
        """Get embedding for a single image"""
        image = self._load_image(image_path)
        return self.encode(image)