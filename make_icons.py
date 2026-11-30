"""Draw the 92x64 unselected/selected icons a .g3a needs (fxsdk generate_g3a), with Pillow."""
from PIL import Image, ImageDraw
import os
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets-cg")
os.makedirs(d, exist_ok=True)
for name, bg, fg in (("icon-uns.png", (250, 246, 232), (40, 40, 40)), ("icon-sel.png", (0, 90, 200), (255, 255, 255))):
    im = Image.new("RGB", (92, 64), bg)
    dr = ImageDraw.Draw(im)
    dr.rectangle((2, 2, 89, 61), outline=fg)
    dr.text((10, 10), "Once upon", fill=fg)
    dr.text((10, 22), "a time...", fill=fg)
    dr.text((10, 42), "TinyLM", fill=fg)
    im.save(os.path.join(d, name))
    print("wrote", name)
