import os
import cv2
import torch
import nvtx
import asyncio
import numpy as np
from typing import List, Dict
from concurrent.futures import ThreadPoolExecutor

from diffusers.models.controlnets import ControlNetModel, MultiControlNetModel
from models.denoiser import Denoiser
from models.postprocess import PostProcessor
from db.identity import Identity

BATCH_SIZE = 1
BATCH_TIMEOUT = 0.1  # seconds
MODEL_GPU_WORKERS = 1

class FaceSwapProcessor:
    def __init__(self):
        self.queue = asyncio.Queue()
        self.result_map = {}
        self.executor = ThreadPoolExecutor(max_workers=MODEL_GPU_WORKERS)
        self.task = None
        self.save_path = './images/swapped_scenes'
        os.makedirs(self.save_path, exist_ok=True)
        self.post_processor = PostProcessor()

    def _init_model(self):
        base_model_path = 'stabilityai/stable-diffusion-xl-base-1.0'
        controlnet_path = f'./checkpoints/ControlNetModel'
        controlnet_depth_path = f'diffusers/controlnet-depth-sdxl-1.0-small'
        
        # Load controlnet models
        controlnet_list = [controlnet_path, controlnet_depth_path]
        controlnet_model_list = []
        for controlnet_path in controlnet_list:
            controlnet = ControlNetModel.from_pretrained(controlnet_path, torch_dtype=torch.float16)
            controlnet_model_list.append(controlnet)
        controlnet = MultiControlNetModel(controlnet_model_list)
        
        model = Denoiser.from_pretrained(
            base_model_path,
            controlnet=controlnet,
            torch_dtype=torch.float16,
            variant='fp16',
            config_path='paths_config.json',
        )
        
        # Optimized sampling schedule for denoising
        sampling_schedule = [999, 845, 730, 587, 443, 310, 193, 116, 53, 13, 0]
        model.set_sampling_schedule(sampling_schedule)
        
        style_id = 1
        instance_token = "<s0><s1>"
        prompt = f"a black and white sketch of a person, in the style of {instance_token} with completely white background, highly detailed, best quality"
        n_prompt = "(lowres, low quality, worst quality:1.2), (text:1.2), watermark, painting, drawing, illustration, glitch, deformed, mutated, cross-eyed, ugly, disfigured (lowres, low quality, worst quality:1.2), (text:1.2), watermark, painting, drawing, illustration, glitch,deformed, mutated, cross-eyed, ugly, disfigured"
        
        model.prepare(style_id, prompt, n_prompt, device='cuda', dtype=torch.float16)
        
        return model
    
    async def start(self):
        """Initialize models and start batch worker"""
        self.model_pool = [self._init_model() for _ in range(MODEL_GPU_WORKERS)]
        self.task = asyncio.create_task(self._batch_worker())
        
    async def shutdown(self):
        """Cleanup resources"""
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass
        
        if self.executor:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self.executor.shutdown)
        
        for model in self.model_pool:
            model.maybe_free_model_hooks()

    async def add_request(self, identity: Identity):
        """Add identity embeddings to processing queue"""
        future = asyncio.Future()
        self.result_map[identity.id] = future
        await self.queue.put(identity)
        return await future

    async def _batch_worker(self):
        """Process batches continuously"""
        while True:
            batch = []
            
            # Collect batch
            while len(batch) < BATCH_SIZE:
                try:
                    item = await asyncio.wait_for(
                        self.queue.get(),
                        timeout=BATCH_TIMEOUT
                    )
                    batch.append(item)
                except asyncio.TimeoutError:
                    if batch:
                        break  # Process partial batch
                    continue

            # Process batch
            with nvtx.annotate("FullBatchProcess", color="green"):
                try:
                    results = await self._process_batch(batch)
                    self._handle_results(batch, results)
                except Exception as e:
                    self._handle_errors(batch, e)
                finally:
                    for _ in batch:
                        self.queue.task_done()

    async def _process_batch(self, batch: List[Identity]):
        """Process a batch of identities with GPU pipelining"""
        process_tasks = []
        for idx, identity in enumerate(batch):
            model = self.model_pool[idx % MODEL_GPU_WORKERS]
            task = asyncio.get_event_loop().run_in_executor(
                self.executor,
                self._generate,
                model, identity
            )
            process_tasks.append(task)
            
        return await asyncio.gather(*process_tasks)
    
    def _generate(self, model, identity):
        print(f"Generating denoised latents for {identity.id}...")
        try:
            pose_info_dict = model.pose_info
            for pose_idx, pose_info in pose_info_dict.items():
                if pose_info['facial_presentation'] == identity.facial_presentation:
                    image = self._denoise(model, identity, pose_info, match_pose=True)
                    # image.save(os.path.join(self.save_path, f"{identity.id}_{pose_info['scene_id']}.jpg"))
                    # images.append(image)
                    try:
                        swapped_scene = self.post_processor.process(
                            image,
                            str(pose_info['scene_id']),
                            str(pose_info['face_id'])
                        )
                    except Exception as e:
                        print(f"Error processing scene for {identity.id}: {str(e)}")
                        continue
                    cv2.imwrite(os.path.join(self.save_path, f"{identity.id}_{pose_info['scene_id']}.jpg"), swapped_scene)
                    
        except Exception as e:
            print(f"Error generating images for {identity.id}: {str(e)}")
    
        return identity.id # Return identity ID and denoised latents
    
    def _convert_embeddings(self, embeddings: Dict[str, List[float]]) -> Dict[str, np.ndarray]:
        """Convert embeddings from list to numpy arrays"""
        return {key: np.array(value, dtype=np.float32) for key, value in embeddings.items()}
    
    def _denoise(self, model, identity, pose_info, match_pose=False):
        identity.embeddings = self._convert_embeddings(identity.embeddings)
        if match_pose:
            face_emb = identity.embeddings[pose_info['pose']]
        else:
            face_emb = np.mean([identity.embeddings['front'], identity.embeddings['left'], identity.embeddings['right']], axis=0)
            
        face_emb = torch.tensor(face_emb)
        t_steps = model.sampling_schedule
        generator = torch.Generator(device='cuda')
        generator.manual_seed(pose_info['seed'])
        image = model(
            image_embeds=face_emb,
            control_mask=pose_info['control_mask_img'],
            image=[pose_info['face_kps_img'], pose_info['depth_img']],
            controlnet_conditioning_scale=[0.8,0.8],
            ip_adapter_scale=0.8,
            num_inference_steps=10,
            guidance_scale=5,
            timesteps=t_steps,
            cross_attention_kwargs={"scale": 1},
            generator=generator
        ).images[0]

        return image
        
    def _handle_results(self, batch, results):
        """Resolve futures with batch results"""
        for req in batch:
            future = self.result_map.pop(req.id, None)
            if future and not future.done():
                result = next((r for r in results if r[0] == req.id), None)
                future.set_result(result[1] if result else None)

    def _handle_errors(self, batch, error):
        """Fail all futures in batch"""
        for req in batch:
            future = self.result_map.pop(req.id, None)
            if future and not future.done():
                future.set_exception(error)