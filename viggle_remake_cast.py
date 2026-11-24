"""Who is who for Viggle Remake: the actors of a clip by face, the photo each one becomes, and where they are in a frame.

"Find people" samples the clip, detects faces (SCRFD det_10g) and groups them by identity (ArcFace w600k_r50, both from
InsightFace buffalo_l, the files our mouth pass already uses). The user picks a photo for each actor in the Plan node.
A keyframe's faces are then matched to those actors, so the painter is told exactly whom to repaint where, also across
hard cuts. SAM 3.1 segments a repainted person so only that person is pasted back into the frame.
"""

import base64
import io
import json
import logging
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import comfy.model_management as mm

LOG = logging.getLogger("SECoursesViggleRemake")
MATCH = 0.32          # ArcFace cosine above which two faces are the same person (w600k_r50: blurred or profile views
                      # of one actor scored 0.32-0.45 on the Office test, different actors below 0.2)
MIN_FACE = 32         # smallest face side in pixels that is matched (25 px faces matched the wrong actor on the Office test)
SMALL_FACE = 90       # a face shorter than this (canvas pixels) is painted in a square crop centred on it


class FaceIndex:
    def __init__(self):
        import onnxruntime as ort
        from insightface.model_zoo.arcface_onnx import ArcFaceONNX
        from insightface.model_zoo.scrfd import SCRFD
        from .codeformer_mouth import model_path
        det_path = model_path("insightface", "models/buffalo_l/det_10g.onnx")
        rec_path = model_path("insightface", "models/buffalo_l/w600k_r50.onnx")
        options = ort.SessionOptions()
        options.log_severity_level = 3
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"]
        self.det = SCRFD(model_file=det_path, session=ort.InferenceSession(det_path, sess_options=options, providers=providers))
        self.det.prepare(ctx_id=0, input_size=(640, 640), det_thresh=.55)
        self.rec = ArcFaceONNX(model_file=rec_path, session=ort.InferenceSession(rec_path, sess_options=options, providers=providers))
        self.rec.prepare(ctx_id=0)

    def faces(self, frame):
        """[(box xyxy, unit embedding)] of an RGB uint8 frame."""
        from insightface.utils import face_align
        bgr = np.ascontiguousarray(frame[..., ::-1])
        boxes, kpss = self.det.detect(bgr, max_num=0)
        out = []
        if boxes is None or not len(boxes):
            return out
        for box, kps in zip(boxes, kpss):
            if min(box[2] - box[0], box[3] - box[1]) < MIN_FACE:
                continue
            emb = self.rec.get_feat(face_align.norm_crop(bgr, landmark=kps))[0]
            out.append(([float(v) for v in box[:4]], emb / max(1e-6, np.linalg.norm(emb))))
        return out


def thumb_b64(frame, box, size=112):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cx, cy, s = (x0 + x1) / 2, (y0 + y1) / 2, max(w, h) * 1.6
    crop = Image.fromarray(frame).crop((int(cx - s / 2), int(cy - s / 2), int(cx + s / 2), int(cy + s / 2))).resize((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    crop.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def find_people(frames, index=None, limit=8):
    """Actors of a clip from sampled RGB uint8 frames: [{id, count, embedding, thumb, frame}] by screen time."""
    index = index or FaceIndex()
    clusters = []
    for f, frame in frames:
        for box, emb in index.faces(frame):
            area = (box[2] - box[0]) * (box[3] - box[1])
            best = max(clusters, key=lambda c: float(c["mean"] @ emb), default=None)
            if best is not None and float(best["mean"] @ emb) > MATCH:
                best["sum"] += emb
                best["mean"] = best["sum"] / np.linalg.norm(best["sum"])
                best["count"] += 1
                if area > best["area"]:
                    best.update(area=area, thumb=thumb_b64(frame, box), frame=f)
            else:
                clusters.append({"sum": emb.copy(), "mean": emb, "count": 1, "area": area, "thumb": thumb_b64(frame, box), "frame": f})
    merged = True
    while merged:  # views that joined different groups early (a profile, a blurred turn) end up in one group
        merged = False
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                if float(clusters[a]["mean"] @ clusters[b]["mean"]) > MATCH:
                    keep, gone = (a, b) if clusters[a]["area"] >= clusters[b]["area"] else (b, a)
                    clusters[keep]["sum"] = clusters[keep]["sum"] + clusters[gone]["sum"]
                    clusters[keep]["mean"] = clusters[keep]["sum"] / np.linalg.norm(clusters[keep]["sum"])
                    clusters[keep]["count"] += clusters[gone]["count"]
                    del clusters[gone]
                    merged = True
                    break
            if merged:
                break
    if len(clusters) > 3:  # one-off detections (a passer-by, a false face) only when there are enough real people
        clusters = [c for c in clusters if c["count"] > 1] or clusters
    clusters.sort(key=lambda c: -c["count"])
    return [{"id": i, "count": c["count"], "embedding": [round(float(v), 5) for v in c["mean"]], "thumb": c["thumb"],
             "frame": c["frame"]} for i, c in enumerate(clusters[:limit])]


def parse_cast(cast_json):
    """{'people': [...]} from the Plan node's widget -> [(photo number, unit embedding)] of the actors that get a photo."""
    try:
        data = json.loads(cast_json) if cast_json and cast_json.strip() else {}
    except ValueError:
        return []
    out = []
    for p in data.get("people", []):
        photo = int(p.get("photo") or 0)
        if photo > 0 and p.get("embedding"):
            emb = np.asarray(p["embedding"], dtype=np.float32)
            out.append((photo, emb / max(1e-6, np.linalg.norm(emb))))
    return out


def match_frame(index, frame, cast):
    """[{'photo', 'box', 'score'}] of the cast actors whose face is in the frame (each actor and each face used once)."""
    faces = index.faces(frame)
    pairs = sorted(((float(emb @ ce), fi, ci) for fi, (_, emb) in enumerate(faces) for ci, (_, ce) in enumerate(cast)), reverse=True)
    used_f, used_c, out = set(), set(), []
    for score, fi, ci in pairs:
        if score < MATCH or fi in used_f or ci in used_c:
            continue
        used_f.add(fi)
        used_c.add(ci)
        out.append({"photo": cast[ci][0], "box": faces[fi][0], "score": round(score, 3)})
    return out


def person_crop(box, W, H, whole):
    """The region painted for one person: head and shoulders (face kept in place), or the upper body for whole-person."""
    x0, y0, x1, y1 = box
    fw, fh = x1 - x0, y1 - y0
    cx = (x0 + x1) / 2
    if fh < SMALL_FACE:  # a small face: a larger square centred on it, so the painter sees the person and the face is the centre
        side = max(6 * fh, 320)
        cy = (y0 + y1) / 2
        l, t = max(0, int(cx - side / 2)), max(0, int(cy - side / 2))
        return l, t, min(W, int(cx + side / 2)), min(H, int(cy + side / 2))
    w = fw * (4.0 if whole else 3.2)
    top = y0 - fh * 1.1
    h = fh * (5.5 if whole else 3.6)
    l, t = max(0, int(cx - w / 2)), max(0, int(top))
    r, b = min(W, int(cx + w / 2)), min(H, int(top + h))
    return l, t, r, b


def paint_size(w, h, megapixels):
    s = math.sqrt(megapixels * 1e6 / max(1, w * h))
    return max(256, round(w * s / 32) * 32), max(256, round(h * s / 32) * 32)


def person_mask(sam_model, crop, face_box, whole):
    """Soft paste mask [H, W] (crop coordinates) of the repainted person: their SAM 3.1 segment limited to the head and
    hair (or, for whole-person, the segment itself), feathered; an ellipse around the head when SAM is unavailable."""
    H, W = crop.shape[1:3]
    x0, y0, x1, y1 = face_box
    fw, fh = x1 - x0, y1 - y0
    head = (max(0, x0 - fw * .5), max(0, y0 - fh * .75), min(W, x1 + fw * .5), min(H, y1 + fh * .9))
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    cx, cy = (head[0] + head[2]) / 2, (head[1] + head[3]) / 2
    rx, ry = max(1.0, (head[2] - head[0]) / 2), max(1.0, (head[3] - head[1]) / 2)
    ellipse = ((((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1).float()
    mask = ellipse
    if sam_model is not None:
        prompt = (head if not whole else (max(0, x0 - fw * 1.3), max(0, y0 - fh * .75), min(W, x1 + fw * 1.3), H))
        try:
            mm.load_model_gpu(sam_model)
            dev, dt = mm.get_torch_device(), sam_model.model.get_dtype()
            sam = sam_model.model.diffusion_model
            img = F.interpolate(crop[..., :3].movedim(-1, 1).float(), size=(1008, 1008), mode="bilinear").to(dev, dt)
            sx, sy = 1008 / W, 1008 / H
            box = torch.tensor([[[prompt[0] * sx, prompt[1] * sy], [prompt[2] * sx, prompt[3] * sy]]], device=dev, dtype=dt)
            logit = sam.forward_segment(img, box_inputs=box)
            logit = sam.forward_segment(img, mask_inputs=logit)
            seg = (F.interpolate(logit.float(), size=(H, W), mode="bilinear")[0, 0] > 0).float().cpu()
            if not whole:
                grown = F.max_pool2d(ellipse[None, None], 2 * int(fw * .2) + 1, 1, int(fw * .2))[0, 0]
                seg = seg * grown
            if seg.sum() > 0.3 * ellipse.sum():
                mask = seg
        except Exception as error:  # an unusable SAM answer falls back to the ellipse
            LOG.warning("[Viggle Remake] SAM 3.1 mask failed (%s); an ellipse is used", error)
    mask = F.max_pool2d(mask[None, None], 7, 1, 3)
    k = max(3, int(min(fw, fh) * .25) | 1)
    mask = F.avg_pool2d(F.pad(mask, (k // 2,) * 4, mode="replicate"), k, 1)[0, 0]
    return mask.clamp(0, 1)
