import json
from pathlib import Path
from typing import List, Tuple, Dict, Any

import cv2
from faster_whisper import WhisperModel
from scenedetect import VideoManager, SceneManager
from scenedetect.detectors import ContentDetector
from paddleocr import PaddleOCR


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def detect_device() -> Tuple[str, str]:
    # device: cpu/cuda; compute_type: float16/int8_float16/float32
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda", "float16"
        return "cpu", "float32"
    except Exception:
        return "cpu", "float32"


def run_shot_detection(video_path: str, threshold: float = 27.0) -> List[Tuple[int, int]]:
    """Return list of scenes as (start_frame, end_frame)."""
    video_manager = VideoManager([video_path])
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=threshold))
    try:
        video_manager.start()
        scene_manager.detect_scenes(frame_source=video_manager)
        scene_list = scene_manager.get_scene_list()
    finally:
        video_manager.release()
    scenes = []
    for start_time, end_time in scene_list:
        scenes.append((start_time.get_frames(), end_time.get_frames()))
    if not scenes:
        # Fallback: one scene for entire video
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        scenes = [(0, max(total - 1, 0))]
    return scenes


def save_keyframes(video_path: str, scenes: List[Tuple[int, int]], out_dir: Path) -> List[Tuple[int, str]]:
    """Save one keyframe (middle frame) per scene. Return list of (frame_idx, path)."""
    ensure_dir(out_dir)
    cap = cv2.VideoCapture(video_path)
    results: List[Tuple[int, str]] = []
    for idx, (start_f, end_f) in enumerate(scenes):
        mid = int((start_f + end_f) / 2)
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        out_path = out_dir / f"kf_{idx:05d}_{mid}.jpg"
        # cv2.imwrite(str(out_path), frame)
        # --- 新增：检查写入是否成功 ---
        write_success = cv2.imwrite(str(out_path), frame)
        if not write_success:
            print(f"Error: Failed to write keyframe to {out_path}. Check path, permissions, or disk space.")
            continue
        # --- 新增结束 ---
        results.append((mid, str(out_path)))
    cap.release()
    return results


def ocr_on_images(ocr: PaddleOCR, image_paths: List[str]) -> Dict[str, Dict[str, Any]]:
    data: Dict[str, Dict[str, Any]] = {}
    for p in image_paths:
        try:
            res = ocr.predict(p, cls=True)
            texts: List[str] = []
            confs: List[float] = []
            if isinstance(res, list):
                for blk in res:
                    for line in blk:
                        txt = line[1][0]
                        conf = float(line[1][1])
                        texts.append(txt)
                        confs.append(conf)
            data[p] = {
                "ocr_text": "\n".join(texts),
                "ocr_conf_avg": sum(confs) / len(confs) if confs else 0.0,
            }
        except Exception:
            data[p] = {"ocr_text": "", "ocr_conf_avg": 0.0}
    return data


def seconds_to_ms(s: float) -> int:
    return int(max(s, 0.0) * 1000)


def assign_scene_index(ts_ms: int, scenes_frames: List[Tuple[int, int]], fps: float) -> int:
    frame_idx = int(ts_ms / 1000.0 * fps)
    for i, (s, e) in enumerate(scenes_frames):
        if s <= frame_idx <= e:
            return i
    return max(0, len(scenes_frames) - 1)


def transcribe_video(model: WhisperModel, video_path: str) -> List[Dict[str, Any]]:
    segments_out: List[Dict[str, Any]] = []
    segments, _ = model.transcribe(
        video_path,
        beam_size=5,
        vad_filter=True,
        temperature=[0.0, 0.2, 0.4],
    )
    for seg in segments:
        segments_out.append({
            "start_ms": seconds_to_ms(seg.start),
            "end_ms": seconds_to_ms(seg.end),
            "text": seg.text.strip(),
            "avg_logprob": getattr(seg, "avg_logprob", None),
            "no_speech_prob": getattr(seg, "no_speech_prob", None),
            "compression_ratio": getattr(seg, "compression_ratio", None),
        })
    return segments_out


def main() -> None:
    downloads = Path("downloads")
    videos = sorted(downloads.glob("*.mp4"))
    if not videos:
        print("No videos found under downloads/*.mp4")
        return

    device, compute_type = detect_device()
    print(f"Whisper device={device}, compute_type={compute_type}")
    asr_model = WhisperModel("model/faster-whisper/faster-whisper-medium", device=device, compute_type=compute_type)
    # asr_model = WhisperModel("large-v3", device=device, compute_type=compute_type)
    print(f"asr_model={asr_model}")
    ocr = PaddleOCR(
        lang='ch',
        # text_detection_model_dir="model/ch_PP-OCRv4_det_server_infer",
        # show_log=False
        )

    for v in videos:
        # video_id = v.stem

        # --- 新增：使用更短的ID ---
        # 为每个视频生成一个简短的唯一ID，避免因文件名过长导致路径问题
        video_id = f"vid_{hash(v.name) & 0xFFFFFFFF:08x}"
        original_video_id = v.stem  # 保存原始文件名，用于最终输出
        # --- 新增：使用更短的ID ---

        base_dir = Path("artifacts") / video_id
        frames_dir = base_dir / "frames"
        ensure_dir(base_dir)
        ensure_dir(frames_dir)

        done_flag = base_dir / ".done"
        if done_flag.exists():
            print(f"Skip {v.name}, already processed.")
            continue

        print(f"[1/4] Shot detection: {v.name}")
        scenes = run_shot_detection(str(v))

        print(f"[2/4] Keyframes saving...")
        keyframes = save_keyframes(str(v), scenes, frames_dir)
        kf_paths = [p for _, p in keyframes]

        print(f"[3/4] OCR on keyframes ({len(kf_paths)}) ...")
        ocr_results = ocr_on_images(ocr, kf_paths)

        print(f"[4/4] ASR transcribe...")
        segs = transcribe_video(asr_model, str(v))

        # Build segments.jsonl (unified schema, minimal MVP)
        print("Writing segments.jsonl ...")
        cap = cv2.VideoCapture(str(v))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.release()
        scenes_frames = scenes

        out_path = base_dir / "segments.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for idx, s in enumerate(segs):
                if not s["text"]:
                    continue
                scene_idx = assign_scene_index(s["start_ms"], scenes_frames, fps)
                # pick keyframe for that scene
                kf_path = keyframes[scene_idx][1] if 0 <= scene_idx < len(keyframes) else ""
                ocr_text = ocr_results.get(kf_path, {}).get("ocr_text", "")
                ocr_conf = ocr_results.get(kf_path, {}).get("ocr_conf_avg", 0.0)

                item = {
                    # "id": f"{video_id}_{s['start_ms']}_{s['end_ms']}_{idx}",
                    # --- 新增：使用更短的ID ---
                    "id": f"{original_video_id}_{s['start_ms']}_{s['end_ms']}_{idx}",
                    # --- 新增结束 ---
                    "source": {
                        # "video_id": video_id,
                        # --- 新增：使用更短的ID ---
                        "video_id": original_video_id,
                        # --- 新增结束 ---
                        "filename": v.name,
                    },
                    "time": {"start_ms": s["start_ms"], "end_ms": s["end_ms"]},
                    "text": {
                        "asr": s["text"],
                        "language": "zh",
                        "confidence": None,
                    },
                    "vision": {
                        "keyframe_path": kf_path,
                        "ocr_text": ocr_text,
                        "ocr_conf": ocr_conf,
                        "labels": [],
                        "features": {},
                    },
                    "audio_events": [],
                    "tags": {},
                }
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        done_flag.touch()
        print(f"Done: {v.name} -> {out_path}")


if __name__ == "__main__":
    main()


