import os
import torch
import decord
import cv2
import numpy as np
from PIL import Image
from dataset import dataset_utils
from evaluation.test_dataloader import load_clip, process_inputs
from einops import rearrange
from utils import vis_utils
from utils.loss_utils import GiouLoss

NMS_IOU = 0.65


class Task:
    def __init__(self, config, annots, vis_output_path=None):
        super().__init__()
        self.config = config
        self.annots = annots
        self.vis_output_path = vis_output_path
        
        # For datatest: all annotations belong to same video
        video_path = annots[0]["video_path"]
        for annot in self.annots:
            assert annot["video_path"] == video_path
        
        self.keys = [
            (annot["annotation_uid"], annot["query_set"])
            for annot in self.annots
        ]

    def run(self, model, config, device):
        video_path = self.annots[0]["video_path"]
        
        if not os.path.exists(video_path):
            print(f"Video {video_path} does not exist")
            return

        for key, annot in zip(self.keys, self.annots):
            annotation_uid = annot["annotation_uid"]
            query_set = annot["query_set"]
            annot_key = f"{annotation_uid}_{query_set}"
            query_frame = annot["query_frame"]
            visual_crop = annot["visual_crop"]
            
            save_path = os.path.join(self.config.inference_cache_path, f'{annot_key}.pt')
            if os.path.isfile(save_path):
                continue

            ret_bboxes, ret_scores = inference_video(
                config, 
                model, 
                video_path, 
                query_frame, 
                visual_crop,
                os.path.join(self.config.inference_cache_path, annot_key),
                device,
                vis_output_path=self.vis_output_path,
                annot_key=annot_key
            )
            
            save_dict = {
                'ret_bboxes': ret_bboxes,
                'ret_scores': ret_scores
            }
            torch.save(save_dict, save_path)


def load_query_from_file(config, query_image_path):
    """
    Load query image from file path
    Returns: tensor in shape [c,h,w] RGB
    """
    query = Image.open(query_image_path).convert('RGB')
    
    # Pad query to square if needed
    if config.dataset.query_padding:
        from torchvision import transforms
        import torch.nn.functional as F
        
        transform = transforms.Compose([transforms.ToTensor()])
        query = transform(query)    # [c,h,w]
        _, h, w = query.shape
        max_size, min_size = max(h, w), min(h, w)
        pad_height = True if h < w else False
        pad_size = (max_size - min_size) // 2
        if pad_height:
            pad_input = [0, pad_size] * 2
        else:
            pad_input = [pad_size, 0] * 2
        transform_pad = transforms.Pad(pad_input)
        query = transform_pad(query)
        
        # Resize query
        query_size = config.dataset.query_size
        query = F.interpolate(query.unsqueeze(0), size=(query_size, query_size), mode='bilinear').squeeze(0)
    else:
        query_size = config.dataset.query_size
        query = query.resize((query_size, query_size))
        query = torch.from_numpy(np.asarray(query) / 255.0).permute(2,0,1)  # RGB, [c,h,w]
    
    return query


def inference_video(config, model, video_path, query_frame, visual_crop, save_path, device, 
                   vis_output_path=None, annot_key=None):
    '''
    Perform VQ2D inference with optional visualization:
        1. Load the query crop and video
        2. Batchify the clips
        3. Do inference
        4. Optionally generate visualization (GIF or images)
    '''
    clip_reader = decord.VideoReader(video_path, num_threads=1)
    owidth, oheight = visual_crop["original_width"], visual_crop["original_height"]
    oshape = (owidth, oheight)

    # Get query - load from file instead of video frame
    query_image_path = visual_crop.get("query_path")
    if query_image_path and os.path.exists(query_image_path):
        query = load_query_from_file(config, query_image_path)
    else:
        print(f"Warning: Query image not found at {query_image_path}")
        return torch.tensor([]), torch.tensor([])

    # Get clip frames
    clip_reader = decord.VideoReader(video_path, num_threads=1)
    origin_fps = int(clip_reader.get_avg_fps())
    vlen = len(clip_reader)
    
    if query_frame >= vlen:
        print(f"=====> WARNING: Going out of range. Video path: {video_path}, Len: {vlen}, query_frame: {query_frame}")

    clip_num_frames = config.dataset.clip_num_frames    # 30
    batch_size = config.train.batch_size
    batch_num_frames = clip_num_frames * batch_size

    inference_time = (query_frame - 1) // batch_num_frames
    if (query_frame - 1) % batch_num_frames != 0:
        inference_time += 1
    
    ret_bboxes, ret_scores = [], []
    all_frames_vis = []  # For visualization
    
    for i in range(inference_time):
        # Get the batch size for the current inference
        idx_start = min(i * batch_num_frames, query_frame-1)
        idx_end = min((i+1) * batch_num_frames, query_frame-1)
        num_frames = idx_end - idx_start
        if num_frames < batch_num_frames:
            num_frames += 1
        batch_size_inference = num_frames // clip_num_frames
        if num_frames % clip_num_frames != 0:
            batch_size_inference += 1
        assert batch_size_inference <= batch_size

        # Index padding
        inference_num_frames = batch_size_inference * clip_num_frames
        frame_idx = list(range(idx_start, idx_end))
        if len(frame_idx) < inference_num_frames:
            num_pad = inference_num_frames - len(frame_idx)
            frame_idx.extend([idx_end] * num_pad)
        
        # Get current clips
        clips_origin, clips = load_clip(config, clip_reader, frame_idx, video_path)
        clips_origin = clips_origin[:num_frames]
        clips = rearrange(clips, '(b t) c h w -> b t c h w', b=batch_size_inference, t=clip_num_frames)

        # Process inputs
        clips = clips.to(device).float()
        query = query.to(device).float()
        clips_raw = clips.clone()
        query_raw = query.clone()
        
        try:
            clips_processed, queries = process_inputs(clips, query)
        except Exception as e:
            print(f"Error processing inputs: {e}")
            print(f"clips.shape={clips.shape}, idx_start={idx_start}, idx_end={idx_end}")
            continue
            
        clips_processed = clips_processed.to(device)
        queries = queries.to(device)

        # Inference
        with torch.no_grad():
            preds, _ = model(clips_processed, queries, fix_backbone=config.model.fix_backbone)
        
        preds_top = get_top_predictions(config, preds, num_frames, oshape)
        ret_bboxes.append(preds_top['bbox'])
        ret_scores.append(preds_top['prob'])
        
        # Store frames and predictions for visualization
        if vis_output_path:
            all_frames_vis.append({
                'frames': clips_origin.cpu(),
                'bboxes': preds_top['bbox'].cpu(),
                'scores': preds_top['prob'].cpu()
            })

    # Concatenate results
    if len(ret_bboxes) > 0:
        ret_bboxes = torch.cat(ret_bboxes, dim=0)
        ret_scores = torch.cat(ret_scores, dim=0)
    else:
        ret_bboxes = torch.tensor([])
        ret_scores = torch.tensor([])
    
    # Generate visualization if requested
    if vis_output_path and len(all_frames_vis) > 0:
        try:
            generate_visualization(
                all_frames_vis, 
                query_raw.cpu(), 
                vis_output_path, 
                annot_key,
                max_frames=300  # Limit to prevent memory issues
            )
        except Exception as e:
            print(f"Warning: Visualization generation failed: {e}")
    
    return ret_bboxes, ret_scores


def generate_visualization(frames_data, query, output_dir, annot_key, max_frames=300):
    """
    Generate GIF visualization of tracking results
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Collect all frames with bboxes
    vis_frames = []
    frame_count = 0
    
    for batch_data in frames_data:
        frames = batch_data['frames']  # [N, C, H, W]
        bboxes = batch_data['bboxes']  # [N, 4]
        scores = batch_data['scores']  # [N]
        
        for i in range(frames.shape[0]):
            if frame_count >= max_frames:
                break
                
            # Convert frame to numpy (H, W, C)
            frame = frames[i].permute(1, 2, 0).numpy()
            frame = (frame * 255).astype(np.uint8)
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            
            # Get bbox and score
            bbox = bboxes[i].numpy()
            score = scores[i].item()
            
            # Draw bbox if score is high enough
            if score > 0.5:
                x1, y1, x2, y2 = bbox.astype(int)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f'{score:.2f}', (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Convert back to RGB for PIL
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            vis_frames.append(Image.fromarray(frame))
            frame_count += 1
        
        if frame_count >= max_frames:
            break
    
    # Save as GIF
    if len(vis_frames) > 0:
        gif_path = os.path.join(output_dir, f'{annot_key}.gif')
        vis_frames[0].save(
            gif_path,
            save_all=True,
            append_images=vis_frames[1:],
            duration=200,  # 200ms per frame = 5 fps
            loop=0,
            optimize=True
        )
        print(f"Saved visualization to {gif_path} ({len(vis_frames)} frames)")
        
        # Also save query image for reference
        if query is not None:
            query_vis = query.permute(1, 2, 0).numpy()
            query_vis = (query_vis * 255).astype(np.uint8)
            query_path = os.path.join(output_dir, f'{annot_key}_query.png')
            Image.fromarray(query_vis).save(query_path)


def get_top_predictions(config, preds, num_frames, oshape):
    '''
    preds with shape [b,t,N,...] or [b,t,...], N is number of anchor box
    '''
    owidth, oheight = oshape
    resize_res = config.dataset.clip_size_coarse

    pred_center = preds['center']
    pred_hw = preds['hw']
    pred_bbox = preds['bbox']
    pred_prob = preds['prob']

    if len(pred_prob.shape) == 3:
        # With anchor
        b, t, N = pred_prob.shape
        pred_prob = rearrange(pred_prob, 'b t N -> (b t) N')
        pred_hw = rearrange(pred_hw, 'b t N c -> (b t) N c')
        pred_center = rearrange(pred_center, 'b t N c -> (b t) N c')
        pred_bbox = rearrange(pred_bbox, 'b t N c -> (b t) N c')

        pred_prob, top_idx = torch.max(pred_prob, dim=-1)
        pred_bbox = torch.gather(pred_bbox, dim=1, index=top_idx.unsqueeze(-1).unsqueeze(-1).repeat(1,1,4)).squeeze()
        pred_hw = torch.gather(pred_hw, dim=1, index=top_idx.unsqueeze(-1).unsqueeze(-1).repeat(1,1,2)).squeeze()
        pred_center = torch.gather(pred_center, dim=1, index=top_idx.unsqueeze(-1).unsqueeze(-1).repeat(1,1,2)).squeeze()
    else:
        b, t = pred_prob.shape
        pred_prob = rearrange(pred_prob, 'b t -> (b t)')
        pred_hw = rearrange(pred_hw, 'b t c -> (b t) c')
        pred_center = rearrange(pred_center, 'b t c -> (b t) c')
        pred_bbox = rearrange(pred_bbox, 'b t c -> (b t) c')

    pred_prob = pred_prob[:num_frames]
    pred_bbox = pred_bbox[:num_frames]
    pred_bbox_processed = process_bbox_prediction(pred_bbox, owidth, oheight, resize_res)
    
    preds = {
        'bbox': pred_bbox_processed.detach().cpu(),
        'prob': pred_prob.detach().cpu(),
    }
    return preds


def process_bbox_prediction(pred_bbox, owidth, oheight, resize_res):
    '''
    pred_bbox, in shape [N,4], value in [0,1], corresponding to resize_res resolution, x1y1x2y2 in torch axis
    process the bounding box by:
        1. clamp the value of padded region
        2. return to original resolution
        3. turn to BoxMode.XYXY_ABS (cv2 axis)
    '''
    max_size, min_size = max(owidth, oheight), min(owidth, oheight)
    diff_size = max_size - min_size
    diff_size_ratio = diff_size / max_size
    diff_size_ratio_half = diff_size_ratio / 2.0

    if owidth >= oheight:
        width_min, width_max = 0.0, 1.0
        height_min, height_max = diff_size_ratio_half, 1.0 - diff_size_ratio_half
    else:
        width_min, width_max = diff_size_ratio_half, 1.0 - diff_size_ratio_half
        height_min, height_max = 0.0, 1.0

    x1, y1, x2, y2 = pred_bbox.split([1,1,1,1], dim=-1)
    x1 = (x1 - height_min) / (height_max - height_min)
    y1 = (y1 - width_min) / (width_max - width_min)
    x2 = (x2 - height_min) / (height_max - height_min)
    y2 = (y2 - width_min) / (width_max - width_min)
    pred_bbox = torch.cat([x1, y1, x2, y2], dim=-1)
    pred_bbox = pred_bbox.clamp(min=0.0, max=1.0)

    pred_bbox = dataset_utils.recover_bbox(pred_bbox, oheight, owidth)
    pred_bbox = dataset_utils.bbox_torchTocv2(pred_bbox)

    return pred_bbox
