"""Discover system fonts at run time, without checking in private font files."""
from functools import lru_cache
from pathlib import Path
import os
import subprocess
import sys

from PIL import ImageFont


@lru_cache(None)
def pingfang():
    # macOS puts the usable TTC in a versioned MobileAsset folder.
    # CoreText can instead return a protected PingFangUI collection.
    if sys.platform == "darwin":
        library = Path(os.sep, "System", "Library")
        for path in [library/"Fonts"/"PingFang.ttc",
                     *sorted(library.glob("AssetsV2/*/*/AssetData/PingFang.ttc"))]:
            if path.is_file():
                return path


@lru_cache(None)
def linux_cjk_face():
    """Ask fontconfig for faces with Simplified Chinese coverage only."""
    if sys.platform != "linux":
        return None
    try:
        listing = subprocess.check_output(
            ["fc-list", ":lang=zh-cn", "-f", "%{file}\t%{index}\n"], text=True,
            stderr=subprocess.DEVNULL, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    for line in sorted(listing.splitlines()):
        filename, sep, index = line.rpartition("\t")
        if sep and index.isdecimal() and Path(filename).is_file():
            return filename, int(index)
    return None


@lru_cache(None)
def font(size, weight=500, latin=False):
    if latin and sys.platform == "darwin":
        try:
            face = ImageFont.truetype("SFNS.ttf", size)
            face.set_variation_by_axes([100, min(96, max(17, size)), 400, weight])
            return face
        except (OSError, ValueError):
            pass
    if os.environ.get("CJK_FONT"):
        return ImageFont.truetype(os.path.expanduser(os.environ["CJK_FONT"]), size)
    path = pingfang()
    if path:
        return ImageFont.truetype(path, size, 11 if weight >= 590 else 7 if weight >= 490 else 3)
    try:
        return ImageFont.truetype("NotoSansCJK-Regular.ttc", size, 2)
    except OSError as error:
        candidate = linux_cjk_face()
        if candidate:
            filename, index = candidate
            return ImageFont.truetype(filename, size, index)
        raise RuntimeError("请安装苹方、fonts-noto-cjk，或用 CJK_FONT 指定简体中文字体文件。") from error
