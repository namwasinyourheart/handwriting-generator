import os
import random
import numpy as np
import cv2
import yaml
from PIL import Image, ImageDraw, ImageFont


# =========================
# LOAD CONFIG
# =========================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

with open(os.path.join(SCRIPT_DIR, "config.yaml"), "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

# Resolve paths relative to project root if they are relative
def resolve_path(p):
    if os.path.isabs(p):
        return p
    return os.path.join(PROJECT_ROOT, p)

FONT_PATH = resolve_path(CFG["font_path"])
OUTPUT_DIR = resolve_path(CFG["output_dir"])

IMG_W = CFG["image"]["width"]
IMG_H = CFG["image"]["height"]

TEXTS_PATH = CFG["texts_path"]
with open(os.path.join(SCRIPT_DIR, TEXTS_PATH), "r", encoding="utf-8") as f:
    TEXTS = [line.strip() for line in f if line.strip()]

num_samples_cfg = CFG.get("num_samples")
if num_samples_cfg is None or num_samples_cfg == -1:
    NUM_SAMPLES = len(TEXTS)
else:
    NUM_SAMPLES = min(num_samples_cfg, len(TEXTS))


def maybe_split_text(text):
    # Loại bỏ việc split ngẫu nhiên để tránh ngắt dòng khi chưa đầy line
    return text


# =========================
# BACKGROUND GENERATION
# =========================
def create_paper_background(w, h):
    bg_cfg = CFG["background"]
    base = np.ones((h, w, 3), dtype=np.uint8) * random.randint(*bg_cfg["color_range"])

    noise = np.random.normal(bg_cfg["noise"]["mean"], bg_cfg["noise"]["std"], (h, w, 3))
    base = np.clip(base + noise, 0, 255).astype(np.uint8)

    return base


def draw_notebook_lines(img, line_ys):
    draw = ImageDraw.Draw(img)
    line_cfg = CFG["lines"]
    img_w, img_h = img.size

    for line_y in line_ys:
        color_val = random.randint(*line_cfg["color_range"])
        draw.line(
            (0, line_y, img_w, line_y),
            fill=(color_val, color_val, color_val),
            width=random.randint(*line_cfg["width_range"])
        )

    margin = line_cfg["margin"]
    draw.line(
        (margin["x"], 0, margin["x"], img_h),
        fill=tuple(margin["color"]),
        width=margin["width"]
    )

    return img


# =========================
# MAIN GENERATE
# =========================
def generate_sample(i, text, font_size=None):
    tr = CFG["text_render"]
    line_cfg = CFG["lines"]
    
    # 1. Khởi tạo font để đo đạc
    if font_size is None:
        fixed = tr["font_size"]["fixed"]
        font_size = fixed if fixed is not None else random.randint(*tr["font_size"]["range"])
    font = ImageFont.truetype(FONT_PATH, font_size)

    try:
        ascent = font.getmetrics()[0]
    except:
        ascent = int(font_size * 0.75)

    def _text_width(txt):
        if not txt: return 0
        return max(int(font.getlength(txt)), ImageDraw.Draw(Image.new("RGB", (1,1))).textbbox((0, 0), txt, font=font)[2])

    # 2. Wrap text để biết số dòng và chiều rộng
    x_start = random.randint(*tr["x_range"])
    
    config_w = CFG["image"].get("width")
    if config_w is not None:
        max_w = config_w - x_start - 15
    else:
        # Nếu width là null, cho phép dòng rất dài để đo đạc thực tế sau
        max_w = 5000 
    
    wrapped_lines = []
    max_line_width_found = 0
    for rl in text.split("\n"):
        line = " ".join(rl.split())
        w_text = _text_width(line)
        if w_text <= max_w:
            wrapped_lines.append(line)
            max_line_width_found = max(max_line_width_found, w_text)
        else:
            words = line.split()
            cur = words[0]
            for w in words[1:]:
                test_w = _text_width(cur + " " + w)
                if test_w <= max_w: 
                    cur += " " + w
                else:
                    wrapped_lines.append(cur)
                    max_line_width_found = max(max_line_width_found, _text_width(cur))
                    cur = w
            wrapped_lines.append(cur)
            max_line_width_found = max(max_line_width_found, _text_width(cur))

    # 3. Tính toán kích thước ảnh
    line_gap = random.randint(*line_cfg["gap_range"])
    padding_top = line_gap
    padding_bottom = line_gap
    
    # Tính Width
    if config_w is not None:
        total_w = config_w
    else:
        # Tự động giãn width: x_start + width text + biên phải (15px)
        total_w = x_start + max_line_width_found + 15
    
    # Tính Height dựa trên config hoặc nội dung
    config_h = CFG["image"].get("height")
    if config_h is not None:
        total_h = config_h
        num_lines_possible = (total_h - padding_top - padding_bottom) // line_gap
        num_lines_to_draw = max(len(wrapped_lines) + 2, num_lines_possible)
    else:
        total_h = padding_top + (len(wrapped_lines)) * line_gap + padding_bottom
        num_lines_to_draw = len(wrapped_lines) + 2
    
    # Tạo danh sách tọa độ y cho các dòng kẻ
    line_ys = []
    for j in range(num_lines_to_draw):
        y_pos = padding_top + j * line_gap + random.randint(*line_cfg["offset_range"])
        if config_h is not None and y_pos > total_h:
            break
        line_ys.append(y_pos)

    # 4. Tạo background và vẽ
    bg = create_paper_background(total_w, total_h)
    img = Image.fromarray(bg)
    if line_cfg.get("enabled", True):
        img = draw_notebook_lines(img, line_ys)
    
    draw = ImageDraw.Draw(img)
    drift_x = 0
    for j, line in enumerate(wrapped_lines):
        y_line = line_ys[j + 1] # bắt đầu từ dòng kẻ thứ 2
        drift_x += random.randint(*tr["x_drift_per_line"])
        color_val = random.randint(*tr["color_range"])
        draw.text((x_start + drift_x, y_line - ascent), line, font=font, fill=(color_val, color_val, color_val))

    img = augment(img)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    img_path = os.path.join(OUTPUT_DIR, f"img_{i:04d}.jpg")
    cv2.imwrite(img_path, img)

    return img_path, "\n".join(wrapped_lines)


def augment(img):
    img = np.array(img)
    aug = CFG["augment"]

    if random.random() < aug["blur"]["prob"]:
        k = aug["blur"]["kernel_size"]
        img = cv2.GaussianBlur(img, (k, k), 0)

    if random.random() < aug["brightness"]["prob"]:
        alpha = 1.0 + random.uniform(*aug["brightness"]["alpha_range"])
        beta = random.randint(*aug["brightness"]["beta_range"])
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    return img


def main():
    labels = []

    if NUM_SAMPLES < len(TEXTS):
        selected = random.sample(TEXTS, NUM_SAMPLES)
    else:
        selected = TEXTS[:]

    # Lấy tên thư mục cha cuối cùng
    parent_dir = os.path.basename(OUTPUT_DIR)

    for i, text in enumerate(selected):
        path, final_text = generate_sample(i, text)
        # Chỉ lấy tên file
        filename = os.path.basename(path)
        # Kết hợp thư mục cha và tên file
        label_path = f"{parent_dir}/{filename}"
        # Loại bỏ các ký tự xuống dòng trong text để label luôn nằm trên 1 dòng
        label_text = " ".join(final_text.split())
        labels.append(f"{label_path}\t{label_text}")

    with open(os.path.join(OUTPUT_DIR, "labels.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(labels))

    print(f"Done! Generated {NUM_SAMPLES} image(s) in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()