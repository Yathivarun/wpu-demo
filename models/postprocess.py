import os
import cv2
import json
import numpy as np
from models.utils import convert_from_image_to_cv2

SCENES_DIR = './images/scenes'
MASKS_DIR = './images/masks'

class PostProcessor:
    def __init__(self):
        self.bgdModel = np.zeros((1, 65), np.float64)
        self.fgdModel = np.zeros((1, 65), np.float64)
        self.scene_images = {f"{img_name.strip('.jpg')}": cv2.imread(os.path.join(SCENES_DIR, img_name)) for img_name in os.listdir(SCENES_DIR) if img_name.endswith('.jpg')}
        self.crops = json.load(open(os.path.join(SCENES_DIR, "crops.json"), 'r'))
    
    def reset_models(self):
        """Reset the background and foreground models for GrabCut."""
        self.bgdModel = np.zeros((1, 65), np.float64)
        self.fgdModel = np.zeros((1, 65), np.float64)
        
    def process(self, image, scene_id, face_id):
        crop = self.crops[scene_id][int(face_id) - 1]
        scene_image_cropped = self.scene_images[scene_id].copy()[crop[1]:crop[3], crop[0]:crop[2]]
        image = convert_from_image_to_cv2(image)
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        
        init_mask = cv2.imread(os.path.join(MASKS_DIR, f"mask_{scene_id}_{face_id}.png"), cv2.IMREAD_GRAYSCALE)
        grabcut_mask = np.where(init_mask == 255, cv2.GC_FGD, cv2.GC_BGD).astype('uint8')
        
        image_resized = cv2.resize(image, (init_mask.shape[1], init_mask.shape[0]), interpolation=cv2.INTER_NEAREST)
        grabcut_result = image_resized.copy()
        cv2.grabCut(
            grabcut_result,
            grabcut_mask,
            None,
            self.bgdModel,
            self.fgdModel,
            5,
            cv2.GC_INIT_WITH_MASK
        )
        self.reset_models()
        
        final_mask = np.where(grabcut_mask == cv2.GC_FGD, 255, 0).astype('uint8')
        foreground = cv2.bitwise_and(image_resized, image_resized, mask=final_mask)
        background_mask = cv2.bitwise_not(final_mask)
        background = cv2.bitwise_and(scene_image_cropped, scene_image_cropped, mask=background_mask)
        composite_result = cv2.add(foreground, background)
        
        swapped_scene = self.scene_images[scene_id].copy()
        swapped_scene[crop[1]:crop[3], crop[0]:crop[2]] = composite_result
                
        return swapped_scene
        
        
        