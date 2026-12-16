from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import pyclipper


@dataclass
class OcrRunConfig:
    padding: int = 50
    max_side_len: int = 1024
    box_score_thresh: float = 0.5
    box_thresh: float = 0.3
    un_clip_ratio: float = 1.6
    do_angle: bool = False
    most_angle: bool = True


@dataclass
class TextBlockResult:
    box: List[List[int]]
    box_score: float
    angle_index: int
    angle_score: float
    text: str
    char_scores: List[float]
    crnn_time_ms: float


@dataclass
class StageTimingsMs:
    decode_ms: float = 0.0
    preprocess_ms: float = 0.0
    det_ms: float = 0.0
    crop_ms: float = 0.0
    cls_ms: float = 0.0
    rec_ms: float = 0.0
    postprocess_ms: float = 0.0
    total_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "server_decode_ms": round(self.decode_ms, 3),
            "server_pre_ms": round(self.preprocess_ms, 3),
            "server_det_ms": round(self.det_ms, 3),
            "server_crop_ms": round(self.crop_ms, 3),
            "server_cls_ms": round(self.cls_ms, 3),
            "server_rec_ms": round(self.rec_ms, 3),
            "server_post_ms": round(self.postprocess_ms, 3),
            "server_total_ms": round(self.total_ms, 3),
        }


@dataclass
class OcrServerResult:
    text: str
    blocks: List[TextBlockResult]
    timings: StageTimingsMs
    image_width: int
    image_height: int
    box_count: int = 0
    model_version: str = "PP-OCRv5-mobile-onnx"
    extra: dict = field(default_factory=dict)


def _make_padding(src: np.ndarray, padding: int) -> np.ndarray:
    if padding <= 0:
        return src
    return cv2.copyMakeBorder(
        src,
        padding,
        padding,
        padding,
        padding,
        cv2.BORDER_CONSTANT,
        value=(255, 255, 255),
    )


def _get_scale_param(src_h: int, src_w: int, target_size: int) -> Tuple[int, int, float, float]:
    dst_w, dst_h = src_w, src_h
    if dst_w > dst_h:
        scale = float(target_size) / float(dst_w)
        dst_w = target_size
        dst_h = int(dst_h * scale)
    else:
        scale = float(target_size) / float(dst_h)
        dst_h = target_size
        dst_w = int(dst_w * scale)

    if dst_w % 32 != 0:
        dst_w = max((dst_w // 32 - 1) * 32, 32)
    if dst_h % 32 != 0:
        dst_h = max((dst_h // 32 - 1) * 32, 32)

    ratio_w = float(dst_w) / float(src_w)
    ratio_h = float(dst_h) / float(src_h)
    return dst_w, dst_h, ratio_w, ratio_h


def _substract_mean_normalize(
    img: np.ndarray, mean_vals: np.ndarray, norm_vals: np.ndarray
) -> np.ndarray:
    arr = img.astype(np.float32)
    arr = (arr - mean_vals) * norm_vals
    arr = np.transpose(arr, (2, 0, 1))  # HWC -> CHW
    return np.expand_dims(arr, axis=0).astype(np.float32)


def _get_min_boxes(box_rect) -> Tuple[np.ndarray, float]:
    max_side_len = max(box_rect[1][0], box_rect[1][1])
    points = cv2.boxPoints(box_rect)
    points = points[np.argsort(points[:, 0])]

    if points[1][1] > points[0][1]:
        index1, index4 = 0, 1
    else:
        index1, index4 = 1, 0

    if points[3][1] > points[2][1]:
        index2, index3 = 2, 3
    else:
        index2, index3 = 3, 2

    min_box = np.array(
        [points[index1], points[index2], points[index3], points[index4]],
        dtype=np.float32,
    )
    return min_box, float(max_side_len)


def _box_score_fast(box: np.ndarray, pred: np.ndarray) -> float:
    h, w = pred.shape[:2]
    xmin = int(np.clip(np.floor(box[:, 0].min()), 0, w - 1))
    xmax = int(np.clip(np.ceil(box[:, 0].max()), 0, w - 1))
    ymin = int(np.clip(np.floor(box[:, 1].min()), 0, h - 1))
    ymax = int(np.clip(np.ceil(box[:, 1].max()), 0, h - 1))

    mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
    pts = np.round(box).astype(np.int32)
    pts[:, 0] -= xmin
    pts[:, 1] -= ymin
    cv2.fillPoly(mask, [pts], 1)
    return float(cv2.mean(pred[ymin : ymax + 1, xmin : xmax + 1], mask)[0])


def _unclip(box: np.ndarray, un_clip_ratio: float):
    area = float(cv2.contourArea(box))
    length = float(cv2.arcLength(box, True))
    if length <= 1e-6:
        return ((0.0, 0.0), (1.0, 1.0), 0.0)
    distance = area * un_clip_ratio / length
    offset = pyclipper.PyclipperOffset()
    poly = [(int(pt[0]), int(pt[1])) for pt in box]
    offset.AddPath(poly, pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    expanded = offset.Execute(distance)
    if not expanded:
        return ((0.0, 0.0), (1.0, 1.0), 0.0)
    pts = np.array(expanded[0], dtype=np.float32).reshape(-1, 1, 2)
    return cv2.minAreaRect(pts)


def _get_rotate_crop_image(src: np.ndarray, box: np.ndarray) -> np.ndarray:
    left = int(np.min(box[:, 0]))
    right = int(np.max(box[:, 0]))
    top = int(np.min(box[:, 1]))
    bottom = int(np.max(box[:, 1]))

    img_crop = src[top:bottom, left:right].copy()
    if img_crop.size == 0:
        return np.zeros((48, 48, 3), dtype=np.uint8)

    pts = box.astype(np.float32).copy()
    pts[:, 0] -= left
    pts[:, 1] -= top

    crop_w = int(max(1, math.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1])))
    crop_h = int(max(1, math.hypot(pts[0][0] - pts[3][0], pts[0][1] - pts[3][1])))

    pts_dst = np.array(
        [[0.0, 0.0], [crop_w, 0.0], [crop_w, crop_h], [0.0, crop_h]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(pts, pts_dst)
    part_img = cv2.warpPerspective(
        img_crop,
        matrix,
        (crop_w, crop_h),
        borderMode=cv2.BORDER_REPLICATE,
    )
    if float(part_img.shape[0]) >= float(part_img.shape[1]) * 1.5:
        part_img = np.rot90(part_img)
    return part_img


def _adjust_angle_img(src: np.ndarray, dst_w: int = 192, dst_h: int = 48) -> np.ndarray:
    h, w = src.shape[:2]
    scale = float(dst_h) / float(max(1, h))
    new_w = max(1, int(w * scale))
    resized = cv2.resize(src, (new_w, dst_h))
    canvas = np.full((dst_h, dst_w, 3), 255, dtype=np.uint8)
    if new_w < dst_w:
        canvas[:, :new_w, :] = resized
    else:
        canvas[:, :, :] = resized[:, :dst_w, :]
    return canvas


class OcrEngineServer:
    """
    CPU ONNX Runtime OCR engine mirroring RapidOcrAndroidOnnx (DbNet + AngleNet + CrnnNet)
    so mobile P0 and server P1/P2 share identical models, normalization, and postprocessing.
    """

    DET_MEAN = np.array([0.485 * 255.0, 0.456 * 255.0, 0.406 * 255.0], dtype=np.float32)
    DET_NORM = np.array(
        [1.0 / (0.229 * 255.0), 1.0 / (0.224 * 255.0), 1.0 / (0.225 * 255.0)],
        dtype=np.float32,
    )
    REC_MEAN = np.array([127.5, 127.5, 127.5], dtype=np.float32)
    REC_NORM = np.array([1.0 / 127.5, 1.0 / 127.5, 1.0 / 127.5], dtype=np.float32)
    REC_DST_HEIGHT = 48

    def __init__(
        self,
        model_dir: Path,
        det_model: str = "ch_PP-OCRv5_det_mobile.onnx",
        cls_model: str = "ch_ppocr_mobile_v2.0_cls_infer.onnx",
        rec_model: str = "ch_PP-OCRv5_rec_mobile.onnx",
        keys_file: str = "ppocrv5_dict.txt",
        num_threads: int = 4,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.num_threads = num_threads

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = num_threads
        sess_opts.inter_op_num_threads = num_threads
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED

        providers = ["CPUExecutionProvider"]

        self.det_session = ort.InferenceSession(
            str(self.model_dir / det_model), sess_options=sess_opts, providers=providers
        )
        self.det_input_name = self.det_session.get_inputs()[0].name
        self.det_output_name = self.det_session.get_outputs()[0].name

        cls_path = self.model_dir / cls_model
        self.cls_session: Optional[ort.InferenceSession] = None
        if cls_path.exists():
            self.cls_session = ort.InferenceSession(
                str(cls_path), sess_options=sess_opts, providers=providers
            )
            self.cls_input_name = self.cls_session.get_inputs()[0].name
            self.cls_output_name = self.cls_session.get_outputs()[0].name

        self.rec_session = ort.InferenceSession(
            str(self.model_dir / rec_model), sess_options=sess_opts, providers=providers
        )
        self.rec_input_name = self.rec_session.get_inputs()[0].name
        self.rec_output_name = self.rec_session.get_outputs()[0].name

        keys_path = self.model_dir / keys_file
        with keys_path.open("r", encoding="utf-8") as f:
            lines = [line.rstrip("\r\n") for line in f]
        # Match RapidOcrAndroidOnnx CrnnNet.cpp: prepend '#' CTC blank, append ' ' space
        self.keys = ["#"] + lines + [" "]

    def warmup(self, loops: int = 2) -> float:
        t0 = time.perf_counter()
        dummy = np.full((320, 640, 3), 255, dtype=np.uint8)
        cv2.putText(dummy, "OCR Warmup 2026", (40, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
        cfg = OcrRunConfig(do_angle=False)
        for _ in range(max(1, loops)):
            self.run_full_on_bgr(dummy, cfg)
        return round((time.perf_counter() - t0) * 1000.0, 3)

    def _detect_boxes(
        self,
        padding_src: np.ndarray,
        dst_w: int,
        dst_h: int,
        ratio_w: float,
        ratio_h: float,
        box_score_thresh: float,
        box_thresh: float,
        un_clip_ratio: float,
    ) -> List[Tuple[np.ndarray, float]]:
        src_h, src_w = padding_src.shape[:2]
        resized = cv2.resize(padding_src, (dst_w, dst_h))
        inp = _substract_mean_normalize(resized, self.DET_MEAN, self.DET_NORM)

        pred = self.det_session.run([self.det_output_name], {self.det_input_name: inp})[0]
        pred_map = pred[0, 0].astype(np.float32)

        cbuf = np.clip(pred_map * 255.0, 0, 255).astype(np.uint8)
        _, thresh_mat = cv2.threshold(cbuf, box_thresh * 255.0, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        dilated = cv2.dilate(thresh_mat, kernel)

        contours, _ = cv2.findContours(dilated, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        long_side_thresh = 3
        max_candidates = 1000
        results: List[Tuple[np.ndarray, float]] = []

        for contour in contours[:max_candidates]:
            if len(contour) <= 2:
                continue
            min_rect = cv2.minAreaRect(contour)
            min_box, long_side = _get_min_boxes(min_rect)
            if long_side < long_side_thresh:
                continue

            score = _box_score_fast(min_box, pred_map)
            if score < box_score_thresh:
                continue

            clip_rect = _unclip(min_box, un_clip_ratio)
            if clip_rect[1][0] < 1.001 and clip_rect[1][1] < 1.001:
                continue

            clip_box, clip_long_side = _get_min_boxes(clip_rect)
            if clip_long_side < long_side_thresh + 2:
                continue

            int_box = np.zeros((4, 2), dtype=np.int32)
            for p in range(4):
                pt_x = int(np.clip(int(clip_box[p][0] / ratio_w), 0, src_w - 1))
                pt_y = int(np.clip(int(clip_box[p][1] / ratio_h), 0, src_h - 1))
                int_box[p] = [pt_x, pt_y]
            results.append((int_box, score))

        results.reverse()
        return results

    def _classify_angles(
        self, part_imgs: List[np.ndarray], do_angle: bool, most_angle: bool
    ) -> List[Tuple[int, float]]:
        if not do_angle or self.cls_session is None or not part_imgs:
            return [(0, 1.0) for _ in part_imgs]

        angles: List[Tuple[int, float]] = []
        for img in part_imgs:
            fit = _adjust_angle_img(img, 192, 48)
            inp = _substract_mean_normalize(fit, self.REC_MEAN, self.REC_NORM)
            out = self.cls_session.run([self.cls_output_name], {self.cls_input_name: inp})[0][0]
            idx = int(np.argmax(out))
            score = float(out[idx])
            angles.append((idx, score))

        if most_angle and angles:
            cnt_180 = sum(1 for idx, _ in angles if idx == 1)
            majority = 1 if cnt_180 >= (len(angles) - cnt_180) else 0
            angles = [(majority, score) for _, score in angles]
        return angles

    def _recognize_single(self, crop_img: np.ndarray) -> Tuple[str, List[float], float]:
        t0 = time.perf_counter()
        h, w = crop_img.shape[:2]
        scale = float(self.REC_DST_HEIGHT) / float(max(1, h))
        dst_w = max(1, int(w * scale))
        resized = cv2.resize(crop_img, (dst_w, self.REC_DST_HEIGHT))
        inp = _substract_mean_normalize(resized, self.REC_MEAN, self.REC_NORM)

        out = self.rec_session.run([self.rec_output_name], {self.rec_input_name: inp})[0][0]
        # out shape: [seq_len, num_classes]
        max_indices = np.argmax(out, axis=1)
        max_values = np.max(out, axis=1)

        chars: List[str] = []
        scores: List[float] = []
        last_idx = 0
        key_size = len(self.keys)

        for i, idx in enumerate(max_indices):
            idx_int = int(idx)
            if idx_int > 0 and idx_int < key_size and not (i > 0 and idx_int == last_idx):
                chars.append(self.keys[idx_int])
                scores.append(round(float(max_values[i]), 4))
            last_idx = idx_int

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return "".join(chars), scores, elapsed_ms

    def run_full_from_bytes(
        self, image_bytes: bytes, config: Optional[OcrRunConfig] = None
    ) -> OcrServerResult:
        cfg = config or OcrRunConfig()
        t_total_start = time.perf_counter()

        t_dec_start = time.perf_counter()
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("Unable to decode uploaded image bytes")
        decode_ms = (time.perf_counter() - t_dec_start) * 1000.0

        result = self.run_full_on_bgr(img_bgr, cfg, decode_ms=decode_ms, total_start=t_total_start)
        return result

    def run_full_on_bgr(
        self,
        img_bgr: np.ndarray,
        config: OcrRunConfig,
        decode_ms: float = 0.0,
        total_start: Optional[float] = None,
    ) -> OcrServerResult:
        t_total_start = total_start if total_start is not None else time.perf_counter()
        orig_h, orig_w = img_bgr.shape[:2]

        # M1: Preprocess (padding + scale param)
        t_pre_start = time.perf_counter()
        origin_max_side = max(orig_w, orig_h)
        if config.max_side_len <= 0 or config.max_side_len > origin_max_side:
            resize_side = origin_max_side
        else:
            resize_side = config.max_side_len
        resize_side += 2 * config.padding

        padding_src = _make_padding(img_bgr, config.padding)
        pad_h, pad_w = padding_src.shape[:2]
        dst_w, dst_h, ratio_w, ratio_h = _get_scale_param(pad_h, pad_w, resize_side)
        preprocess_ms = (time.perf_counter() - t_pre_start) * 1000.0

        # M2: Text Detection
        t_det_start = time.perf_counter()
        text_boxes = self._detect_boxes(
            padding_src,
            dst_w,
            dst_h,
            ratio_w,
            ratio_h,
            config.box_score_thresh,
            config.box_thresh,
            config.un_clip_ratio,
        )
        det_ms = (time.perf_counter() - t_det_start) * 1000.0

        # M3: Text Region Crop & Perspective Warp
        t_crop_start = time.perf_counter()
        part_imgs = [_get_rotate_crop_image(padding_src, box) for box, _ in text_boxes]
        crop_ms = (time.perf_counter() - t_crop_start) * 1000.0

        # Optional Angle Classification
        t_cls_start = time.perf_counter()
        angles = self._classify_angles(part_imgs, config.do_angle, config.most_angle)
        for i, (angle_idx, _) in enumerate(angles):
            if angle_idx == 1:
                part_imgs[i] = cv2.rotate(part_imgs[i], cv2.ROTATE_180)
        cls_ms = (time.perf_counter() - t_cls_start) * 1000.0

        # M4: Text Recognition
        t_rec_start = time.perf_counter()
        rec_outputs = [self._recognize_single(crop) for crop in part_imgs]
        rec_ms = (time.perf_counter() - t_rec_start) * 1000.0

        # M5: Postprocess
        t_post_start = time.perf_counter()
        blocks: List[TextBlockResult] = []
        lines: List[str] = []
        for i, ((box, box_score), (angle_idx, angle_score), (text, scores, crnn_ms)) in enumerate(
            zip(text_boxes, angles, rec_outputs)
        ):
            unpadded_box = [
                [int(pt[0]) - config.padding, int(pt[1]) - config.padding] for pt in box
            ]
            blocks.append(
                TextBlockResult(
                    box=unpadded_box,
                    box_score=round(float(box_score), 4),
                    angle_index=angle_idx,
                    angle_score=round(float(angle_score), 4),
                    text=text,
                    char_scores=scores,
                    crnn_time_ms=round(crnn_ms, 3),
                )
            )
            lines.append(text)
        full_text = "\n".join(lines)
        postprocess_ms = (time.perf_counter() - t_post_start) * 1000.0
        total_ms = (time.perf_counter() - t_total_start) * 1000.0

        timings = StageTimingsMs(
            decode_ms=decode_ms,
            preprocess_ms=preprocess_ms,
            det_ms=det_ms,
            crop_ms=crop_ms,
            cls_ms=cls_ms,
            rec_ms=rec_ms,
            postprocess_ms=postprocess_ms,
            total_ms=total_ms,
        )
        return OcrServerResult(
            text=full_text,
            blocks=blocks,
            timings=timings,
            image_width=orig_w,
            image_height=orig_h,
            box_count=len(blocks),
        )

    def run_recognize_crops_from_bytes(
        self,
        crop_bytes_list: List[bytes],
        do_angle: bool = False,
        most_angle: bool = True,
        image_width: int = 0,
        image_height: int = 0,
    ) -> OcrServerResult:
        """
        P2 (Hybrid Execution) server-side path:
        Accepts pre-detected and pre-cropped text region JPEG bytes from mobile,
        then performs M4 (Recognition) + M5 (Postprocess) on server CPU.
        """
        t_total_start = time.perf_counter()

        t_dec_start = time.perf_counter()
        part_imgs: List[np.ndarray] = []
        for idx, raw in enumerate(crop_bytes_list):
            arr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Unable to decode crop image #{idx}")
            part_imgs.append(img)
        decode_ms = (time.perf_counter() - t_dec_start) * 1000.0

        t_cls_start = time.perf_counter()
        angles = self._classify_angles(part_imgs, do_angle, most_angle)
        for i, (angle_idx, _) in enumerate(angles):
            if angle_idx == 1:
                part_imgs[i] = cv2.rotate(part_imgs[i], cv2.ROTATE_180)
        cls_ms = (time.perf_counter() - t_cls_start) * 1000.0

        t_rec_start = time.perf_counter()
        rec_outputs = [self._recognize_single(crop) for crop in part_imgs]
        rec_ms = (time.perf_counter() - t_rec_start) * 1000.0

        t_post_start = time.perf_counter()
        blocks: List[TextBlockResult] = []
        lines: List[str] = []
        for (angle_idx, angle_score), (text, scores, crnn_ms) in zip(angles, rec_outputs):
            blocks.append(
                TextBlockResult(
                    box=[],
                    box_score=1.0,
                    angle_index=angle_idx,
                    angle_score=round(float(angle_score), 4),
                    text=text,
                    char_scores=scores,
                    crnn_time_ms=round(crnn_ms, 3),
                )
            )
            lines.append(text)
        full_text = "\n".join(lines)
        postprocess_ms = (time.perf_counter() - t_post_start) * 1000.0
        total_ms = (time.perf_counter() - t_total_start) * 1000.0

        timings = StageTimingsMs(
            decode_ms=decode_ms,
            preprocess_ms=0.0,
            det_ms=0.0,
            crop_ms=0.0,
            cls_ms=cls_ms,
            rec_ms=rec_ms,
            postprocess_ms=postprocess_ms,
            total_ms=total_ms,
        )
        return OcrServerResult(
            text=full_text,
            blocks=blocks,
            timings=timings,
            image_width=image_width,
            image_height=image_height,
            box_count=len(blocks),
        )
