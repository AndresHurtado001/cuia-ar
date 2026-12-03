import cv2
import numpy as np
import os

try:
    from PIL import Image, ImageDraw, ImageFont
    _FONT_PATH = None
    for _path in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                  "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
                  "/usr/share/fonts/google-noto/NotoSans-Regular.ttf",
                  "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
                  "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                  "/usr/share/fonts/google-noto/NotoSerif-CondensedBlack.ttf"]:
        if os.path.exists(_path):
            _FONT_PATH = _path
            break
    _PIL_FONT = ImageFont.truetype(_FONT_PATH, 16)
    _PIL_FONT_SMALL = ImageFont.truetype(_FONT_PATH, 14)
    _HAS_PIL = True
except Exception:
    _HAS_PIL = False


def put_text(frame, text, pos, color=(0, 255, 0), size=0.55):
    if _HAS_PIL:
        font = _PIL_FONT_SMALL if size < 0.5 else _PIL_FONT
        x, y = pos
        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        draw.text((x, y), text, fill=(color[2], color[1], color[0]), font=font)
        frame[:] = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    else:
        cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, size, color, 2)
