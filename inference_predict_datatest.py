import os
import pprint
import random
import numpy as np
import torch
import torch.nn.parallel
import torch.optim
import argparse
import json
import tqdm
from queue import Empty as QueueEmpty
import cv2
from PIL import Image

import torch.utils.data
import torch.utils.data.distributed
from torch import multiprocessing as mp

from config.config import config, update_config
from utils import exp_utils
from evaluation import eval_utils
from evaluation.task_inference_predict_datatest import Task
from model.corr_clip_spatial_transformer2_anchor_2heads_hnm import ClipMatcher


class WorkerWithDevice(mp.Process):
    def __init__(self, config, task_queue, results_queue, worker_id, device_id):
        self.config = config
        self.device_id = device_id
        self.worker_id = worker_id
        super().__init__(target=self.work, args=(task_queue, results_queue))

    def work(self, task_queue, results_queue):

        device = torch.device(f"cuda:{self.device_id}")

        model = ClipMatcher(self.config).to(device)
        print('Model with {} parameters'.format(sum(p.numel() for p in model.parameters())))
        checkpoint = torch.load(self.config.model.cpt_path, map_location='cpu')
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.eval()
        del checkpoint

        while True:
            try:
                task = task_queue.get(timeout=1.0)
            except QueueEmpty:
                break
            key_name = task.run(model, self.config, device)
            results_queue.put(key_name)
            del task
        del model


def perform_vq2d_inference(annotations, config):
    num_gpus = torch.cuda.device_count()
    mp.set_start_method("forkserver", force=True)

    task_queue = mp.Queue()
    for _, annots in annotations.items():
        vis_output_path = getattr(config, 'vis_output_path', None)
        task = Task(config, annots, vis_output_path=vis_output_path)
        task_queue.put(task)
    # Results will be stored in this queue
    results_queue = mp.Queue()

    num_processes = min(num_gpus, 1)  # Use 1 GPU for datatest

    pbar = tqdm.tqdm(
        desc=f"Computing VQ2D predictions on datatest",
        position=0,
        total=len(annotations),
    )
    workers = [
        WorkerWithDevice(config, task_queue, results_queue, i, i % max(num_gpus, 1))
        for i in range(num_processes)
    ]
    # Start workers
    for worker in workers:
        worker.start()
    # Update progress bar
    n_completed = 0
    while n_completed < len(annotations):
        _ = results_queue.get()
        n_completed += 1
        pbar.update()
    # Wait for workers to finish
    for worker in workers:
        worker.join()
    pbar.close()


def create_datatest_annotations(datatest_dir):
    """
    Create annotations structure from datatest directory
    Expected structure:
    datatest/
        ObjectName_0/
            drone_video.mp4
            object_images/
                img_1.jpg
                img_2.jpg
                img_3.jpg
    """
    annotations = {}
    
    for object_folder in os.listdir(datatest_dir):
        object_path = os.path.join(datatest_dir, object_folder)
        if not os.path.isdir(object_path):
            continue
            
        video_path = os.path.join(object_path, 'drone_video.mp4')
        query_imgs_dir = os.path.join(object_path, 'object_images')
        
        if not os.path.exists(video_path):
            print(f"Warning: Video not found in {object_path}")
            continue
        if not os.path.exists(query_imgs_dir):
            print(f"Warning: object_images not found in {object_path}")
            continue
            
        # Get query images
        query_images = sorted([f for f in os.listdir(query_imgs_dir) if f.endswith(('.jpg', '.png', '.jpeg'))])
        if not query_images:
            print(f"Warning: No query images found in {query_imgs_dir}")
            continue
        
        # Use first query image
        query_img_path = os.path.join(query_imgs_dir, query_images[0])
        
        # Get video info
        cap = cv2.VideoCapture(video_path)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        
        # Load query image to get crop dimensions
        query_img = cv2.imread(query_img_path)
        qh, qw = query_img.shape[:2]
        
        # Create annotation for this test case
        clip_uid = object_folder
        annot = {
            "video_path": video_path,  # Add video_path at top level
            "clip_uid": clip_uid,
            "query_frame": total_frames - 1,  # Search entire video
            "annotation_uid": f"{object_folder}_test",
            "query_set": "test",
            "metadata": {
                "annotation_uid": f"{object_folder}_test",
                "query_set": "test",
                "video_path": video_path,
                "query_image_path": query_img_path,
            },
            "visual_crop": {
                "original_width": width,
                "original_height": height,
                "x": 0,
                "y": 0,
                "width": qw,
                "height": qh,
                "frame_number": 0,
                "query_path": query_img_path,  # Add query_path for task file
            }
        }
        
        annotations[clip_uid] = [annot]
        print(f"Added test case: {object_folder} (video: {width}x{height}, {total_frames} frames @ {fps}fps)")
    
    return annotations


def parse_args():
    parser = argparse.ArgumentParser(description='Run inference on datatest')
    parser.add_argument(
        '--cfg', help='experiment configure file name', required=True, type=str)
    parser.add_argument(
        '--datatest-dir', default='./datatest', type=str, help='Path to datatest directory')
    args, rest = parser.parse_known_args()
    update_config(args.cfg)
    return args


if __name__ == '__main__':
    args = parse_args()
    logger, output_dir, tb_log_dir = exp_utils.create_logger(config, args.cfg, phase='datatest')
    
    config.inference_cache_path = os.path.join(output_dir, 'inference_cache_datatest')
    os.makedirs(config.inference_cache_path, exist_ok=True)
    
    # Create visualization output directory
    config.vis_output_path = os.path.join(output_dir, 'visualizations')
    os.makedirs(config.vis_output_path, exist_ok=True)
    
    logger.info(pprint.pformat(args))
    logger.info(pprint.pformat(config))

    # set random seeds
    torch.cuda.manual_seed_all(config.seed)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)

    # Create annotations from datatest directory
    print(f"\n=== Loading datatest from {args.datatest_dir} ===")
    clipwise_annotations_list = create_datatest_annotations(args.datatest_dir)
    
    if not clipwise_annotations_list:
        print("Error: No valid test cases found in datatest directory!")
        exit(1)
    
    print(f"\nFound {len(clipwise_annotations_list)} test cases")
    print("="*50)

    perform_vq2d_inference(clipwise_annotations_list, config)
    
    print("\n=== Inference Complete ===")
    print(f"Results saved to: {config.inference_cache_path}")
    print(f"Visualizations saved to: {config.vis_output_path}")
