import argparse
from collections import defaultdict

import cv2
import numpy as np
from ultralytics import YOLO

from utils import (
    REFEREE, TEAM_A, TEAM_B,
    estimate_pitch, fit_role_model, hex_to_lab, lab_to_bgr,
    shirt_feature, stands_on_pitch, vote_track_role,
)

ROLE_COLORS = {
    TEAM_A: (255, 100, 0),
    TEAM_B: (0, 0, 255),
    REFEREE: (0, 255, 255),
}
MIN_TRACK_FRAMES = 8 


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("input", nargs="?", default="match.mp4")
    p.add_argument("--output", default="output.mp4")
    p.add_argument("--model", default="yolo11m.pt",
                   help="yolo11n.pt faster, yolo11m/l.pt more accurate")
    p.add_argument("--imgsz", type=int, default=1280,
                   help="more -> smaller players are more visible (slower)")
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--device", default=None, help="for example 0 or cpu")
    p.add_argument("--referee-color", default=None,
                   help='color of the judges uniform, for example "#000000" (optional)')
    p.add_argument("--clusters", type=int, default=4,
                   help="2 teams + referee + goalkeepers")
    p.add_argument("--no-pitch-filter", action="store_true",
                   help="do not discard people outside the lawn area")
    p.add_argument("--show", action="store_true", help="show window")
    return p.parse_args()


# --------------------------------------------------------------------------
# Stage 1: detection + tracking + colors
# --------------------------------------------------------------------------
def analyse(args):
    model = YOLO(args.model)
    video = cv2.VideoCapture(args.input)
    if not video.isOpened():
        raise RuntimeError(f"Can not open the video: {args.input}")
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    frames = []                      
    track_feats = defaultdict(list)  
    pitch = estimate_pitch(np.zeros((108, 192, 3), np.uint8))

    n = 0
    while True:
        ok, frame = video.read()
        if not ok:
            break

        if n % 15 == 0: 
            pitch = estimate_pitch(frame)

        res = model.track(
            frame, persist=True, classes=[0], conf=args.conf,
            imgsz=args.imgsz, tracker="bytetrack.yaml",
            device=args.device, verbose=False,
        )[0]

        dets = []
        if res.boxes is not None and len(res.boxes):
            ids = (res.boxes.id.int().cpu().tolist()
                   if res.boxes.id is not None else [-1] * len(res.boxes))
            for tid, xyxy in zip(ids, res.boxes.xyxy.cpu().numpy()):
                if not args.no_pitch_filter and not stands_on_pitch(frame, xyxy, pitch):
                    continue
                feat = shirt_feature(frame, xyxy, pitch)
                if feat is None:
                    continue
                dets.append((tid, xyxy, feat))
                if tid >= 0:
                    track_feats[tid].append(feat)
        frames.append(dets)

        n += 1
        if n % 100 == 0:
            print(f"[1/2] analysis: {n}/{total} frames")

    video.release()
    return frames, track_feats


# --------------------------------------------------------------------------
# Role model
# --------------------------------------------------------------------------
def build_roles(args, frames, track_feats):
    ids, feats, weights = [], [], []
    for tid, fl in track_feats.items():
        if len(fl) >= MIN_TRACK_FRAMES:
            ids.append(tid)
            feats.append(np.median(fl, axis=0))
            weights.append(len(fl))

    if len(feats) < 6:
        feats = [d[2] for f in frames for d in f]
        weights = [1] * len(feats)

    referee_lab = hex_to_lab(args.referee_color) if args.referee_color else None
    role_model = fit_role_model(
        feats, weights, n_clusters=args.clusters, referee_lab=referee_lab
    )

    track_roles = {tid: vote_track_role(fl, role_model)
                   for tid, fl in track_feats.items()}
    return role_model, track_roles


def save_palette(role_model, path="palette.png"):
    k = len(role_model.centers)
    img = np.full((70, 150 * k, 3), 30, np.uint8)
    for i, (c, role) in enumerate(zip(role_model.centers, role_model.roles)):
        x = i * 150
        img[:45, x:x + 150] = lab_to_bgr(c)
        cv2.putText(img, role, (x + 5, 63), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1)
    cv2.imwrite(path, img)


# --------------------------------------------------------------------------
# Stage 2: drawing
# --------------------------------------------------------------------------
def render(args, frames, role_model, track_roles):
    video = cv2.VideoCapture(args.input)
    fps = video.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(
        args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
    )
    if not writer.isOpened():
        raise RuntimeError("Can not create the output video")

    try:
        for n, dets in enumerate(frames):
            ok, frame = video.read()
            if not ok:
                break

            counts = {TEAM_A: 0, TEAM_B: 0, REFEREE: 0}
            for tid, box, feat in dets:
                role = track_roles.get(tid) or role_model.role_of(feat)
                counts[role] += 1
                x1, y1, x2, y2 = map(int, box)
                color = ROLE_COLORS[role]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, role, (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            cv2.rectangle(frame, (0, 0), (min(w, 650), 45), (20, 20, 20), -1)
            cv2.putText(
                frame,
                f"Team A: {counts[TEAM_A]}  Team B: {counts[TEAM_B]}  "
                f"Referees: {counts[REFEREE]}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2,
            )
            writer.write(frame)

            if args.show:
                cv2.imshow("Football ML Analysis", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if (n + 1) % 100 == 0:
                print(f"[2/2] recording: {n + 1}/{len(frames)} frames")
    finally:
        video.release()
        writer.release()
        cv2.destroyAllWindows()


def main():
    args = parse_args()
    frames, track_feats = analyse(args)
    print(f"Tracks found: {len(track_feats)}")

    role_model, track_roles = build_roles(args, frames, track_feats)
    for c, role, wgt in zip(role_model.centers, role_model.roles, role_model.weights):
        print(f"  cluster {tuple(int(v) for v in c)} -> {role} (weight {int(wgt)})")
    save_palette(role_model)

    render(args, frames, role_model, track_roles)
    print(f"Ready: {args.output} (cluster palette: palette.png)")


if __name__ == "__main__":
    main()
