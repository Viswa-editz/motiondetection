import cv2
import time
import argparse
import numpy as np
import os
import platform
import threading
import shutil
from ultralytics import YOLO
MOTION_THRESHOLD = 50         
ALERT_DURATION = 2.5          
VIDEO_SAVE_PATH = "recordings"
IMAGE_SAVE_PATH = "snapshots"
SKIP_FRAMES = 2              
ALERT_SOUND_FILE = "alert.wav"  
os.makedirs(VIDEO_SAVE_PATH, exist_ok=True)
os.makedirs(IMAGE_SAVE_PATH, exist_ok=True)
def _play_sound_thread():
    system = platform.system().lower()
    try:
        if system == "windows":
            import winsound
            if os.path.exists(ALERT_SOUND_FILE):
                winsound.PlaySound(ALERT_SOUND_FILE, winsound.SND_FILENAME | winsound.SND_ASYNC)
            else:
                winsound.Beep(1000, 1000)
        else:
            try:
                from playsound import playsound
                if os.path.exists(ALERT_SOUND_FILE):
                    playsound(ALERT_SOUND_FILE, block=False)
                    return
            except Exception:
                pass
            if shutil.which("aplay"):
                if os.path.exists(ALERT_SOUND_FILE):
                    os.system(f"aplay {ALERT_SOUND_FILE} &")
                else:
                    os.system("play -nq -t alsa synth 0.3 sine 1000 &> /dev/null &")
            elif shutil.which("afplay"):
                if os.path.exists(ALERT_SOUND_FILE):
                    os.system(f"afplay {ALERT_SOUND_FILE} &")
                else:
                    os.system("afplay /System/Library/Sounds/Glass.aiff &")
            else:
                print("⚠️ No sound utility found for alert.")
    except Exception as e:
        print("⚠️ Sound error:", e)

def play_alert_sound():
    """Start sound playback in a thread to avoid blocking main loop."""
    t = threading.Thread(target=_play_sound_thread, daemon=True)
    t.start()
def detect_motion(prev_boxes, curr_boxes):
    """Return list of current boxes that moved considerably vs prev."""
    motions = []
    for curr in curr_boxes:
        x1, y1, x2, y2, conf, cls = curr
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        for prev in prev_boxes:
            px1, py1, px2, py2, _, _ = prev
            pcx, pcy = (px1 + px2) / 2, (py1 + py2) / 2
            dist = np.hypot(cx - pcx, cy - pcy)
            if dist > MOTION_THRESHOLD:
                motions.append(curr)
                break
    return motions

def results_to_detections(results):
    """Convert ultralytics results object to list [[x1,y1,x2,y2,conf,cls], ...]"""
    dets = []
    if results and len(results) > 0:
        boxes = results[0].boxes
        if boxes is None:
            return dets
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy()
        for i in range(len(xyxy)):
            x1, y1, x2, y2 = xyxy[i]
            conf = float(confs[i])
            cls = int(clss[i])
            dets.append([x1, y1, x2, y2, conf, cls])
    return dets

def draw_boxes(frame, detections, class_names, alert_text=None, fps=None):
    for det in detections:
        x1, y1, x2, y2, conf, cls = det
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
        label = f"{class_names.get(int(cls), str(cls))} {conf:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(frame, label, (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if alert_text:
        cv2.putText(frame, alert_text, (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
    if fps:
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
def main(args):
    print("Loading model:", args.model)
    model = YOLO(args.model)

    try:
        class_names = model.model.names
    except Exception:
        class_names = {i: str(i) for i in range(1000)}
    target_classes = args.classes.split(",") if args.classes else ["person", "cat", "dog", "bird"]

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {args.camera_index}")
    raw_fps = cap.get(cv2.CAP_PROP_FPS)
    fps = raw_fps if raw_fps and not np.isnan(raw_fps) and raw_fps > 1 else 20.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    prev_dets = []
    alert_time = 0
    recording = False
    writer = None
    last_alert_played = 0

    frame_counter = 0
    start_time = time.time()

    print(f"Camera resolution: {width}x{height}, FPS (used) = {fps}")
    print("Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Camera read failed.")
            break

        frame_counter += 1

        # show live frames while skipping some inferences for speed
        if frame_counter % SKIP_FRAMES != 0:
            cv2.imshow("Smart Motion Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # run inference (use model(frame, ...) which is fast)
        results = model(frame, conf=args.confidence, iou=args.iou, verbose=False)
        detections = results_to_detections(results)

        # filter to only target classes
        detections = [d for d in detections if class_names.get(int(d[5]), "").lower() in [c.lower() for c in target_classes]]

        motions = detect_motion(prev_dets, detections)
        alert_text = None

        if motions:
            moved_classes = [class_names.get(int(d[5]), str(d[5])) for d in motions]
            alert_text = f"⚠️ Motion: {', '.join(sorted(set(moved_classes)))}"
            alert_time = time.time()

            # play sound at most once every 2 seconds
            if time.time() - last_alert_played > 2:
                print("ALERT: playing sound")
                play_alert_sound()
                last_alert_played = time.time()

            # Save snapshot
            img_name = os.path.abspath(os.path.join(IMAGE_SAVE_PATH, f"motion_{int(time.time())}.jpg"))
            ok = cv2.imwrite(img_name, frame)
            if ok and os.path.exists(img_name):
                print("Saved snapshot:", img_name)
            else:
                print("Failed to save snapshot to:", img_name)

            # Start recording if not already started
            if not recording:
                # ensure fps is sane
                out_fps = fps if fps > 1 else 20.0
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                vid_name = os.path.abspath(os.path.join(VIDEO_SAVE_PATH, f"motion_{int(time.time())}.mp4"))
                writer = cv2.VideoWriter(vid_name, fourcc, out_fps, (width, height))
                if writer is None or not writer.isOpened():
                    print("Failed to open VideoWriter for:", vid_name)
                    writer = None
                else:
                    recording = True
                    print("Started recording:", vid_name)

        elif recording and (time.time() - alert_time > ALERT_DURATION):
            # stop recording gracefully
            recording = False
            if writer:
                writer.release()
                writer = None
                print("Stopped recording.")

        # compute displayed fps
        elapsed = time.time() - start_time
        fps_display = frame_counter / elapsed if elapsed > 0 else 0.0

        # draw overlays
        if time.time() - alert_time < ALERT_DURATION:
            draw_boxes(frame, detections, class_names, alert_text, fps_display)
        else:
            draw_boxes(frame, detections, class_names, fps=fps_display)

        # write frame if recording
        if recording and writer:
            # write a copy to be safe
            writer.write(frame.copy())

        cv2.imshow("Smart Motion Detection", frame)
        prev_dets = detections

        # quit key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # cleanup
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print("Exited cleanly.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optimized Motion Detection + Alerts using YOLOv8")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="YOLO model (default yolov8n.pt — faster).")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--classes", type=str, default="person", help="comma-separated target classes (default person)")
    args = parser.parse_args()
    main(args)