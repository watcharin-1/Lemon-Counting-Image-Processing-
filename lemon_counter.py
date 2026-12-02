#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Lemon Counter  -  Term Project (Image Processing)

โปรแกรมเดียวสำหรับนับลูกมะนาวในภาพต้นมะนาว (ใช้วิธีเดียวกันกับทุกภาพ)

ขั้นตอนการประมวลผล
  1. Resize + Gaussian blur          ลด noise / ทำให้ขนาดภาพใกล้เคียงกัน
  2. Color segmentation (HSV + RGB)  แยกสีเหลือง-ส้มของมะนาวออกจากใบไม้สีเขียว / เหลืองอมเขียว
  3. Morphology (open, close, fill)  ลบจุดรบกวน, อุดรู
  4. Distance transform              หาจุดศูนย์กลางของแต่ละลูก (ขนาดมะนาวประมาณอัตโนมัติ)
  5. Marker-controlled Watershed     แยกลูกที่ติดกัน / ซ้อนกัน
  6. Filter + Count                  กรองบริเวณเล็ก/ผิดรูปทิ้ง แล้วนับ

วิธีใช้
  python lemon_counter.py lemon_tree1.jpg lemon_tree2.jpg lemon_tree3.jpg lemon_tree4.jpg
  python lemon_counter.py lemon_tree*.jpg --out results --save-steps
  python lemon_counter.py lemon_tree4.jpg --min-radius-ratio 0.5 --sat-min 90   # ปรับพารามิเตอร์เอง

ต้องติดตั้ง:  pip install opencv-python numpy scipy scikit-image
"""

import argparse
import glob
import os
import sys

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed


# ----------------------------------------------------------------------------
# พารามิเตอร์ทั้งหมด (ผู้ใช้ปรับได้จาก command line)
# ----------------------------------------------------------------------------
def get_args():
    p = argparse.ArgumentParser(description="Count lemons in tree images")
    p.add_argument("images", nargs="+", help="ไฟล์ภาพ (รองรับ wildcard เช่น lemon_tree*.jpg)")
    p.add_argument("--out", default="results", help="โฟลเดอร์สำหรับบันทึกผลลัพธ์")
    p.add_argument("--save-steps", action="store_true",
                   help="บันทึกภาพของแต่ละขั้นตอน (ใช้ใส่รายงาน)")
    p.add_argument("--max-size", type=int, default=1280,
                   help="ด้านยาวสุดของภาพหลัง resize (px)")
    p.add_argument("--blur", type=int, default=5, help="ขนาด kernel ของ Gaussian blur (เลขคี่)")

    # --- color segmentation ---
    p.add_argument("--hue-min", type=int, default=8, help="Hue ต่ำสุด (OpenCV 0-179)")
    p.add_argument("--hue-max", type=int, default=30, help="Hue สูงสุด (OpenCV 0-179)")
    p.add_argument("--sat-min", type=int, default=110, help="Saturation ต่ำสุด (0-255)")
    p.add_argument("--val-min", type=int, default=70, help="Value ต่ำสุด (0-255)")
    p.add_argument("--gr-max", type=float, default=1.02,
                   help="G/R สูงสุด (ใบเหลืองอมเขียวมี G > R จึงถูกตัดออก)")
    p.add_argument("--yellow-min", type=int, default=70,
                   help="(R+G)/2 - B ต่ำสุด (ความเหลือง)")

    # --- morphology (เป็นสัดส่วนของขนาดภาพ) ---
    p.add_argument("--open-ratio", type=float, default=0.004,
                   help="ขนาด kernel ของ opening = ratio x ด้านยาวของภาพ")
    p.add_argument("--close-ratio", type=float, default=0.006,
                   help="ขนาด kernel ของ closing = ratio x ด้านยาวของภาพ")

    # --- watershed / filter (เป็นสัดส่วนของรัศมีมะนาวที่ประมาณได้) ---
    p.add_argument("--min-radius-ratio", type=float, default=0.30,
                   help="รัศมีของลูกที่ยอมรับ >= ratio x รัศมีอ้างอิง (ยิ่งต่ำ ยิ่งนับลูกเล็ก/ลูกที่ถูกบังมากขึ้น)")
    p.add_argument("--peak-dist-ratio", type=float, default=0.7,
                   help="ระยะห่างต่ำสุดระหว่างศูนย์กลาง 2 ลูก = ratio x รัศมีอ้างอิง")
    p.add_argument("--region-gr-max", type=float, default=0.85,
                   help="ค่าเฉลี่ย G/R สูงสุดของบริเวณที่นับเป็นมะนาว (ใบอมเขียว G/R ~0.9-1.0)")
    p.add_argument("--min-area-ratio", type=float, default=0.15,
                   help="พื้นที่ต่ำสุดของลูก = ratio x พื้นที่วงกลมรัศมีอ้างอิง")
    p.add_argument("--min-solidity", type=float, default=0.65,
                   help="solidity (area/convex area) ต่ำสุด เพื่อตัดเศษใบไม้ที่รูปร่างผิดปกติ")
    p.add_argument("--ref-percentile", type=float, default=90.0,
                   help="percentile ของยอด distance transform ที่ใช้เป็นฐานประมาณขนาดมะนาว")
    p.add_argument("--core-ratio", type=float, default=1.4,
                   help="ตัดบริเวณที่ไกลจากศูนย์กลางเกิน ratio x รัศมี (ตัดส่วนเกินที่ติดมา)")
    p.add_argument("--ref-radius", type=float, default=0.0,
                   help="กำหนดรัศมีมะนาวอ้างอิงเอง (px) ถ้า 0 = ประมาณอัตโนมัติ")
    return p.parse_args()


# ----------------------------------------------------------------------------
# ขั้นตอนย่อย
# ----------------------------------------------------------------------------
def resize_keep_ratio(img, max_size):
    h, w = img.shape[:2]
    scale = max_size / max(h, w)
    if scale >= 1.0:  # ไม่ขยายภาพ ถ้าเล็กกว่า max_size อยู่แล้ว
        return img
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def color_mask(img_bgr, a):
    """แยกพิกเซลสีเหลือง-ส้ม (ผิวมะนาว) ออกจากใบไม้ / ผนัง / พื้นหลัง"""
    k = a.blur if a.blur % 2 == 1 else a.blur + 1
    blur = cv2.GaussianBlur(img_bgr, (k, k), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    b, g, r = [c.astype(np.float32) for c in cv2.split(blur)]

    gr = g / (r + 1.0)                 # มะนาว G/R ต่ำ, ใบเหลืองอมเขียว G/R >= 1
    yellowness = (r + g) / 2.0 - b     # สีเหลืองจะมี B ต่ำมาก

    m = ((h >= a.hue_min) & (h <= a.hue_max) &
         (s >= a.sat_min) & (v >= a.val_min) &
         (gr <= a.gr_max) & (yellowness >= a.yellow_min))
    return (m * 255).astype(np.uint8), gr


def clean_mask(mask, a):
    """Morphology: opening ลบเส้น/จุดเล็ก, closing อุดช่องว่าง, fill holes"""
    long_side = max(mask.shape)
    ko = max(3, int(round(a.open_ratio * long_side)) | 1)
    kc = max(3, int(round(a.close_ratio * long_side)) | 1)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc))

    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k_close)
    m = ndi.binary_fill_holes(m > 0).astype(np.uint8) * 255
    return m, ko, kc


def estimate_ref_radius(dist, a):
    """ประมาณรัศมีมะนาวทั่วไปในภาพ จากยอดของ distance transform (ไม่ต้องตั้งค่าตามภาพ)
    - หายอดทั้งหมด แล้วดูค่า percentile สูง (ลูกใหญ่/เต็มลูก) เป็นฐาน
    - เอาเฉพาะยอดที่ไม่เล็กกว่า 60% ของค่าฐาน แล้วหา median -> รัศมีอ้างอิง
    เศษใบไม้ชิ้นเล็กๆ จึงไม่ดึงค่าอ้างอิงให้ต่ำลง"""
    if a.ref_radius > 0:
        return a.ref_radius
    pk = peak_local_max(dist, min_distance=3, threshold_abs=3, exclude_border=False)
    if len(pk) == 0:
        return 0.0
    vals = dist[pk[:, 0], pk[:, 1]]
    base = np.percentile(vals, a.ref_percentile)
    big = vals[vals >= 0.6 * base]
    return float(np.median(big))


def split_and_count(mask, a, gr_map):
    """Distance transform + marker-controlled watershed -> label map + รายการลูกที่ผ่านเกณฑ์"""
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    dist_s = cv2.GaussianBlur(dist, (0, 0), 2)

    r_ref = estimate_ref_radius(dist_s, a)
    if r_ref <= 0:
        return dist_s, 0.0, np.zeros(mask.shape, np.int32), []

    min_r = a.min_radius_ratio * r_ref
    min_dist = max(3, int(a.peak_dist_ratio * r_ref))

    peaks = peak_local_max(dist_s, min_distance=min_dist, threshold_abs=min_r,
                           labels=(mask > 0).astype(np.int32), exclude_border=False)
    markers = np.zeros(mask.shape, np.int32)
    for i, (y, x) in enumerate(peaks, start=1):
        markers[y, x] = i

    labels = watershed(-dist_s, markers, mask=(mask > 0))

    ref_area = np.pi * r_ref ** 2
    H, W = mask.shape
    lemons = []
    for lb, (py, px) in enumerate(peaks, start=1):
        r_p = float(dist_s[py, px])
        R = int(np.ceil(a.core_ratio * r_p))
        y0, y1 = max(0, py - R), min(H, py + R + 1)
        x0, x1 = max(0, px - R), min(W, px + R + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        # ตัดส่วนที่ล้นออกไปไกลจากศูนย์กลาง (เช่น ใบไม้สีเหลืองที่ติดกับลูกมะนาว)
        disk = (yy - py) ** 2 + (xx - px) ** 2 <= (a.core_ratio * r_p) ** 2
        region = np.zeros((y1 - y0, x1 - x0), np.uint8)
        region[(labels[y0:y1, x0:x1] == lb) & disk] = 1
        area = int(region.sum())
        if area < a.min_area_ratio * ref_area:
            continue
        cnts, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
                                   offset=(x0, y0))
        c = max(cnts, key=cv2.contourArea)
        hull_area = cv2.contourArea(cv2.convexHull(c))
        solidity = cv2.contourArea(c) / hull_area if hull_area > 0 else 0
        if solidity < a.min_solidity:
            continue
        # ตัดใบไม้สีเหลืองอมเขียว: ผิวมะนาวมีค่าเฉลี่ย G/R ต่ำกว่าใบไม้ชัดเจน
        if float(gr_map[y0:y1, x0:x1][region > 0].mean()) > a.region_gr_max:
            continue
        lemons.append({"label": lb, "area": area, "center": (int(px), int(py)),
                       "radius": int(r_p), "contour": c})
    return dist_s, r_ref, labels, lemons


def draw_result(img, lemons):
    out = img.copy()
    for i, L in enumerate(lemons, start=1):
        cv2.drawContours(out, [L["contour"]], -1, (255, 0, 255), 2)
        cv2.circle(out, L["center"], 3, (0, 0, 255), -1)
        cv2.putText(out, str(i), (L["center"][0] - 8, L["center"][1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(out, str(i), (L["center"][0] - 8, L["center"][1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (230, 34), (0, 0, 0), -1)
    cv2.putText(out, f"Lemons: {len(lemons)}", (8, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
    return out


def colorize_labels(labels):
    out = np.zeros(labels.shape + (3,), np.uint8)
    rng = np.random.RandomState(1)
    for lb in np.unique(labels):
        if lb == 0:
            continue
        out[labels == lb] = rng.randint(60, 255, 3)
    return out


# ----------------------------------------------------------------------------
# main pipeline (ใช้กับทุกภาพเหมือนกัน)
# ----------------------------------------------------------------------------
def count_lemons(path, a, out_dir=None):
    img0 = cv2.imread(path)
    if img0 is None:
        raise FileNotFoundError(path)
    img = resize_keep_ratio(img0, a.max_size)

    raw_mask, gr_map = color_mask(img, a)
    mask, ko, kc = clean_mask(raw_mask, a)
    dist_s, r_ref, labels, lemons = split_and_count(mask, a, gr_map)
    result = draw_result(img, lemons)

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        name = os.path.splitext(os.path.basename(path))[0]
        cv2.imwrite(os.path.join(out_dir, f"{name}_result.png"), result)
        if a.save_steps:
            dn = cv2.normalize(dist_s, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            dn = cv2.applyColorMap(dn, cv2.COLORMAP_JET)
            cv2.imwrite(os.path.join(out_dir, f"{name}_1_original.png"), img)
            cv2.imwrite(os.path.join(out_dir, f"{name}_2_color_mask.png"), raw_mask)
            cv2.imwrite(os.path.join(out_dir, f"{name}_3_morphology.png"), mask)
            cv2.imwrite(os.path.join(out_dir, f"{name}_4_distance.png"), dn)
            cv2.imwrite(os.path.join(out_dir, f"{name}_5_watershed.png"), colorize_labels(labels))

    info = {"count": len(lemons), "ref_radius": r_ref, "open_k": ko, "close_k": kc,
            "size": img.shape[:2]}
    return info


def main():
    a = get_args()
    files = []
    for pattern in a.images:
        files.extend(sorted(glob.glob(pattern)) or [pattern])

    print(f"{'file':<22}{'size':>12}{'ref radius':>12}{'count':>8}")
    print("-" * 54)
    total = 0
    for f in files:
        try:
            info = count_lemons(f, a, a.out)
        except FileNotFoundError:
            print(f"{os.path.basename(f):<22} (ไม่พบไฟล์)")
            continue
        h, w = info["size"]
        print(f"{os.path.basename(f):<22}{f'{w}x{h}':>12}{info['ref_radius']:>12.1f}{info['count']:>8}")
        total += info["count"]
    print("-" * 54)
    print(f"{'total':<46}{total:>8}")
    print(f"\nผลลัพธ์ถูกบันทึกไว้ที่โฟลเดอร์: {a.out}/")


if __name__ == "__main__":
    sys.exit(main())
