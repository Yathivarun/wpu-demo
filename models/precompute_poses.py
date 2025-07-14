import os

import cv2
import numpy as np
from PIL import Image

from insightface.app import FaceAnalysis
from controlnet_aux import MidasDetector
from diffusers.utils import load_image
from utils import resize_img, convert_from_image_to_cv2, draw_kps

POSE_DIR = 'images/poses'

# Load face encoder
app = FaceAnalysis(name='antelopev2', root='./checkpoints', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))

# Load depth detector
midas = MidasDetector.from_pretrained("lllyasviel/Annotators")

os.makedirs(os.path.join(POSE_DIR, "processed_imgs"), exist_ok=True)

# Iterate over pose images
for pose_file in os.listdir(POSE_DIR):
    # Skip non-image files
    if not pose_file.endswith('.jpg'):
        continue
    
    pose_path = os.path.join(POSE_DIR, pose_file)
    pose_name = pose_file.split('.')[0]
    
    # Load image
    pose_image = load_image(pose_path)
    pose_image = resize_img(pose_image)
    
    # Landmark preprocessing
    face_info = app.get(cv2.cvtColor(np.array(pose_image), cv2.COLOR_RGB2BGR))
    pose_image_cv2 = convert_from_image_to_cv2(pose_image)
    face_info = sorted(face_info, key=lambda x:(x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1] # only use the maximum face
    face_kps = draw_kps(pose_image, face_info['kps'])
    
    width, height = face_kps.size
    control_mask = np.zeros([height, width, 3])
    x1, y1, x2, y2 = face_info["bbox"]
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    control_mask[y1:y2, x1:x2] = 255
    control_mask = Image.fromarray(control_mask.astype(np.uint8))
    
    # Depth_preprocessing
    processed_image_midas = midas(pose_image)
    processed_image_midas = processed_image_midas.resize(pose_image.size)
    
    # Save processed images
    face_kps.save(os.path.join(POSE_DIR, f'processed_imgs/{pose_name}_face_kps.png'))
    processed_image_midas.save(os.path.join(POSE_DIR, f'processed_imgs/{pose_name}_depth.png'))
    control_mask.save(os.path.join(POSE_DIR, f'processed_imgs/{pose_name}_control_mask.png'))
    print(f"Saved processed images for {pose_name}")