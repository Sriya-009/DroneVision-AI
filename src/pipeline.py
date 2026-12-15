from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

def process_video(input_path, detection_output_path, segmentation_output_path,
                  detections_path, object_summary_path, environment_summary_path,
                  model_name="yolo11n.pt", confidence=0.25, sample_rate=2,
                  tracking=True, enable_segmentation=True,
                  segmentation_model="nvidia/segformer-b0-finetuned-ade-512-512",
                  overlay_alpha=0.45, progress_callback=None):
    """Detect on every source frame; preserve source FPS/resolution. Segmentation is sampled."""
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise RuntimeError("Ultralytics missing. Run pip install -r requirements.txt") from e
    detector = YOLO(model_name)
    segmenter = processor = torch = Image = None
    device = "cpu"
    if enable_segmentation:
        try:
            import torch as torch_module
            from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
            from PIL import Image as PILImage
            torch, Image = torch_module, PILImage
            processor = SegformerImageProcessor.from_pretrained(segmentation_model)
            segmenter = SegformerForSemanticSegmentation.from_pretrained(segmentation_model)
            segmenter.eval()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            segmenter.to(device)
        except Exception as e:
            raise RuntimeError(f"Could not load segmentation model: {e}") from e
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError("Could not open video. Convert it to H.264 MP4 and retry.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if width <= 0 or height <= 0:
        cap.release(); raise RuntimeError("Invalid video dimensions.")
    det_path, seg_path = Path(detection_output_path), Path(segmentation_output_path)
    det_path.parent.mkdir(parents=True, exist_ok=True)
    codec = cv2.VideoWriter_fourcc(*"mp4v")
    det_writer = cv2.VideoWriter(str(det_path), codec, fps, (width, height))
    seg_interval = max(1, round(fps / max(1, sample_rate)))
    seg_writer = cv2.VideoWriter(str(seg_path), codec, max(1.0, fps / seg_interval), (width, height)) if enable_segmentation else None
    if not det_writer.isOpened() or (enable_segmentation and not seg_writer.isOpened()):
        cap.release(); det_writer.release()
        if seg_writer: seg_writer.release()
        raise RuntimeError("Could not create MP4 output. Try an H.264 MP4 source.")
    rows, ids_by_class = [], defaultdict(set)
    env_totals, env_counts = defaultdict(float), defaultdict(int)
    frame_no = det_count = seg_count = 0
    keywords = {
        "building": ("building", "house", "skyscraper", "wall", "roof"),
        "road": ("road", "street", "path", "sidewalk", "pavement", "runway"),
        "tree": ("tree", "palm"),
        "vegetation": ("grass", "plant", "vegetation", "field", "forest", "bush", "flower"),
        "water": ("water", "river", "lake", "sea", "ocean", "pool"),
        "bare_land": ("earth", "sand", "soil", "dirt", "rock", "mountain"),
    }
    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            # Every source frame is passed through detection/tracking.
            res = (detector.track(frame, persist=True, conf=confidence, verbose=False, tracker="bytetrack.yaml")
                   if tracking else detector.predict(frame, conf=confidence, verbose=False))[0]
            det_writer.write(res.plot())
            boxes = res.boxes
            if boxes is not None:
                for i in range(len(boxes)):
                    cid = int(boxes.cls[i].item())
                    label = detector.names.get(cid, str(cid)) if isinstance(detector.names, dict) else detector.names[cid]
                    score, xy = float(boxes.conf[i].item()), boxes.xyxy[i].tolist()
                    tid = int(boxes.id[i].item()) if tracking and boxes.id is not None else None
                    if tid is not None: ids_by_class[label].add(tid)
                    rows.append({"frame":frame_no,"timestamp_seconds":round(frame_no/fps,3),"object":label,
                                 "confidence":round(score,4),"track_id":tid,"x1":round(xy[0],1),
                                 "y1":round(xy[1],1),"x2":round(xy[2],1),"y2":round(xy[3],1)})
                    det_count += 1
            # Segmentation is deliberately sampled; it creates a separate preview MP4.
            if enable_segmentation and frame_no % seg_interval == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                inputs = processor(images=Image.fromarray(rgb), return_tensors="pt")
                inputs = {k:v.to(device) for k,v in inputs.items()}
                with torch.no_grad():
                    out = segmenter(**inputs)
                    logits = torch.nn.functional.interpolate(out.logits, size=(height,width), mode="bilinear", align_corners=False)
                    mask = logits.argmax(1)[0].cpu().numpy().astype(np.int32)
                palette = np.zeros((height,width,3), dtype=np.uint8)
                for cid in np.unique(mask):
                    name = str(segmenter.config.id2label.get(int(cid), f"class_{cid}")).lower()
                    seed = int(cid)*37+19
                    palette[mask==cid] = ((seed*3)%220+30,(seed*7)%220+30,(seed*11)%220+30)
                    for feature, words in keywords.items():
                        if any(w in name for w in words):
                            env_totals[feature] += float(np.mean(mask==cid)*100)
                            env_counts[feature] += 1
                            break
                seg_writer.write(cv2.addWeighted(frame,1-overlay_alpha,palette,overlay_alpha,0))
                seg_count += 1
            frame_no += 1
            if progress_callback and (frame_no % 5 == 0 or frame_no == total):
                progress_callback(frame_no,total or frame_no,f"Processed {frame_no}/{total or frame_no} frames · {det_count} detections")
    finally:
        cap.release(); det_writer.release()
        if seg_writer: seg_writer.release()
    cols=["frame","timestamp_seconds","object","confidence","track_id","x1","y1","x2","y2"]
    df=pd.DataFrame(rows,columns=cols); df.to_csv(detections_path,index=False)
    if df.empty: obj=pd.DataFrame(columns=["object","detections","unique_tracks"])
    else:
        obj=df.groupby("object").agg(detections=("object","size"),unique_tracks=("track_id",lambda s:s.dropna().nunique())).reset_index().sort_values("detections",ascending=False)
    obj.to_csv(object_summary_path,index=False)
    env=[{"feature":k,"average_pixel_percent":round(env_totals[k]/max(env_counts[k],1),2)} for k in sorted(env_totals)]
    pd.DataFrame(env,columns=["feature","average_pixel_percent"]).to_csv(environment_summary_path,index=False)
    return {"frames":frame_no,"detections":det_count,"unique_tracks":sum(map(len,ids_by_class.values())),
            "object_categories":int(df.object.nunique()) if not df.empty else 0,"segmentation_frames":seg_count,
            "source_fps":fps,"segmentation_fps":max(1.0,fps/seg_interval)}
