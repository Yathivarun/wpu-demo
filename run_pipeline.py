import os
import json
import torch
import argparse
import numpy as np
from PIL import Image
from datetime import datetime

# Import your existing modules
from models.face_encoder import FaceEncoder
from models.denoiser import Denoiser
from models.postprocess import PostProcessor
from models.utils import resize_img, load_image
from diffusers.models.controlnets import ControlNetModel, MultiControlNetModel


def parse_args():
    parser = argparse.ArgumentParser(description='Face Sketch Generation and Scene Swap Pipeline')
    parser.add_argument('--face', type=str, required=True, help='Path to input face image')
    parser.add_argument('--scene', type=int, required=True, choices=[1, 2, 3, 4, 5], 
                        help='Scene ID (1-5) to swap face into')
    parser.add_argument('--presentation', type=str, required=True, 
                        choices=['perceived_masculine', 'perceived_feminine'],
                        help='Facial presentation type')
    parser.add_argument('--pose', type=str, default=None, 
                        choices=['front', 'left', 'right'],
                        help='Specific pose (if not provided, will auto-select from scene)')
    parser.add_argument('--output', type=str, default='./output', 
                        help='Output directory for generated images')
    parser.add_argument('--identity-id', type=str, default=None,
                        help='Custom identity ID (default: timestamp)')
    return parser.parse_args()


def load_models():
    """Initialize all required models"""
    print("Loading models...")
    
    # 1. Face encoder
    face_encoder = FaceEncoder()
    print("✓ Face encoder loaded")
    
    # 2. Denoiser (SDXL + ControlNet + IP-Adapter)
    base_model_path = 'stabilityai/stable-diffusion-xl-base-1.0'
    controlnet_path = './checkpoints/ControlNetModel'
    controlnet_depth_path = 'diffusers/controlnet-depth-sdxl-1.0-small'
    
    # Load controlnet models
    controlnet_list = [controlnet_path, controlnet_depth_path]
    controlnet_model_list = []
    for cp in controlnet_list:
        controlnet = ControlNetModel.from_pretrained(cp, torch_dtype=torch.float16)
        controlnet_model_list.append(controlnet)
    controlnet = MultiControlNetModel(controlnet_model_list)
    
    denoiser = Denoiser.from_pretrained(
        base_model_path,
        controlnet=controlnet,
        torch_dtype=torch.float16,
        variant='fp16',
        config_path='paths_config.json',
    )
    print("✓ Denoiser loaded")
    
    # 3. Set sampling schedule
    sampling_schedule = [999, 845, 730, 587, 443, 310, 193, 116, 53, 13, 0]
    denoiser.set_sampling_schedule(sampling_schedule)
    
    # 4. Prepare denoiser with style and prompts
    style_id = 1
    instance_token = "<s0><s1>"
    prompt = f"a black and white sketch of a person, in the style of {instance_token} with completely white background, highly detailed, best quality"
    n_prompt = "(lowres, low quality, worst quality:1.2), (text:1.2), watermark, painting, drawing, illustration, glitch, deformed, mutated, cross-eyed, ugly, disfigured (lowres, low quality, worst quality:1.2), (text:1.2), watermark, painting, drawing, illustration, glitch,deformed, mutated, cross-eyed, ugly, disfigured"
    
    denoiser.prepare(style_id, prompt, n_prompt, device='cuda', dtype=torch.float16)
    print("✓ Denoiser prepared with LoRA, IP-Adapter, and poses")
    
    # 5. Post-processor
    post_processor = PostProcessor()
    print("✓ Post-processor loaded")
    
    return face_encoder, denoiser, post_processor


def extract_face_embeddings(face_encoder, face_image_path):
    """Extract face embeddings from input image"""
    print(f"\nExtracting face embeddings from: {face_image_path}")
    
    # Load and encode face
    face_image = load_image(face_image_path)
    face_embedding = face_encoder.encode(face_image)
    
    print("✓ Face embeddings extracted")
    return face_embedding


def find_matching_pose(pose_info, scene_id, presentation, pose=None):
    """Find matching pose from pose_info.json"""
    matches = []
    
    for pose_idx, info in pose_info.items():
        if info['scene_id'] == scene_id and info['facial_presentation'] == presentation:
            if pose is None or info['pose'] == pose:
                matches.append((pose_idx, info))
    
    if not matches:
        raise ValueError(f"No matching pose found for scene={scene_id}, presentation={presentation}, pose={pose}")
    
    # Return first match (or could implement selection logic)
    pose_idx, pose_data = matches[0]
    print(f"✓ Found matching pose: Index={pose_idx}, Scene={pose_data['scene_id']}, "
          f"Face={pose_data['face_id']}, Pose={pose_data['pose']}")
    
    return pose_idx, pose_data


def generate_sketch(denoiser, face_embedding, pose_idx, pose_info):
    """Generate sketch using denoiser"""
    print("\nGenerating sketch...")
    
    pose_data = pose_info[pose_idx]
    
    # Convert embedding to tensor
    face_emb = torch.tensor(face_embedding, dtype=torch.float16)
    
    # Get pose-specific images
    face_kps_img = pose_data['face_kps_img']
    control_mask_img = pose_data['control_mask_img']
    depth_img = pose_data['depth_img']
    
    # Generate sketch
    t_steps = denoiser.sampling_schedule
    generator = torch.Generator(device='cuda')
    generator.manual_seed(pose_data['seed'])
    
    image = denoiser(
        image_embeds=face_emb,
        control_mask=control_mask_img,
        image=[face_kps_img, depth_img],
        controlnet_conditioning_scale=[0.8, 0.8],
        ip_adapter_scale=0.8,
        num_inference_steps=10,
        guidance_scale=5,
        timesteps=t_steps,
        cross_attention_kwargs={"scale": 1},
        generator=generator
    ).images[0]
    
    print("✓ Sketch generated successfully")
    return image, pose_data


def swap_face_to_scene(post_processor, sketch_image, scene_id, face_id):
    """Swap generated sketch into scene"""
    print(f"\nSwapping face into scene {scene_id}...")
    
    try:
        swapped_scene = post_processor.process(
            sketch_image,
            str(scene_id),
            str(face_id)
        )
        print("✓ Face swapped successfully")
        return swapped_scene
    except Exception as e:
        print(f"✗ Error swapping face: {str(e)}")
        return None


def save_outputs(sketch_image, swapped_scene, output_dir, identity_id, scene_id):
    """Save generated images"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save sketch
    sketch_path = os.path.join(output_dir, f"{identity_id}_sketch.jpg")
    sketch_image.save(sketch_path)
    print(f"✓ Sketch saved: {sketch_path}")
    
    # Save swapped scene if available
    if swapped_scene is not None:
        import cv2
        swap_path = os.path.join(output_dir, f"{identity_id}_scene_{scene_id}.jpg")
        cv2.imwrite(swap_path, swapped_scene)
        print(f"✓ Swapped scene saved: {swap_path}")
    
    return sketch_path


def main():
    args = parse_args()
    
    # Validate inputs
    if not os.path.exists(args.face):
        raise FileNotFoundError(f"Face image not found: {args.face}")
    
    # Generate identity ID
    identity_id = args.identity_id or datetime.now().strftime("%Y%m%d%H%M%S")
    
    print("="*60)
    print("Face Sketch Generation & Scene Swap Pipeline")
    print("="*60)
    print(f"Input Face: {args.face}")
    print(f"Scene: {args.scene}")
    print(f"Presentation: {args.presentation}")
    print(f"Pose: {args.pose or 'auto-select'}")
    print(f"Identity ID: {identity_id}")
    print(f"Output Directory: {args.output}")
    print("="*60)
    
    # Step 1: Load all models
    face_encoder, denoiser, post_processor = load_models()
    
    # Step 2: Extract face embeddings
    face_embedding = extract_face_embeddings(face_encoder, args.face)
    
    # Step 3: Find matching pose from pose_info
    pose_idx, pose_data = find_matching_pose(
        denoiser.pose_info, 
        args.scene, 
        args.presentation,
        args.pose
    )
    
    # Step 4: Generate sketch
    sketch_image, pose_data = generate_sketch(
        denoiser, 
        face_embedding, 
        pose_idx, 
        denoiser.pose_info
    )
    
    # Step 5: Swap face into scene
    swapped_scene = swap_face_to_scene(
        post_processor,
        sketch_image,
        pose_data['scene_id'],
        pose_data['face_id']
    )
    
    # Step 6: Save outputs
    save_outputs(sketch_image, swapped_scene, args.output, identity_id, args.scene)
    
    print("\n" + "="*60)
    print("Pipeline completed successfully!")
    print("="*60)


if __name__ == "__main__":
    main()