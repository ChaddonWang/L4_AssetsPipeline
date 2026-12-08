"""Lay out the front, top and side atlas images without reprojecting the part."""
from pathlib import Path

from PIL import Image


def orthographic_sheet(paths, folder):
    if len(paths) != 3:
        raise ValueError("需要正、顶、侧三张同尺度正交图")
    panels = []
    original_size = None
    for path in paths:
        with Image.open(path) as source:
            image = source.convert("RGBA")
        if original_size is not None and image.size != original_size:
            raise ValueError("三张同尺度图册原图须具有相同的画布尺寸")
        original_size = image.size
        alpha = image.getchannel("A")
        box = alpha.getbbox()
        if box is None or alpha.getextrema()[0] == 255:
            raise ValueError("每个零件视图需要透明背景和可见轮廓")
        panels.append(image.crop(box))

    # Remove transparent margins only. All three views retain their original pixel scale.
    margin = 32
    width = sum(panel.width for panel in panels) + (len(panels) + 1) * margin
    height = max(panel.height for panel in panels) + 2 * margin
    sheet = Image.new("RGB", (width, height), "white")
    x = margin
    for panel in panels:
        sheet.paste(panel, (x, (height - panel.height) // 2), panel)
        x += panel.width + margin
    output = Path(folder) / "front_top_side.png"
    sheet.save(output)
    return output
