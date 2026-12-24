"""Encode a stream of RGB24 frames through FFmpeg on PATH."""
import subprocess


def video(path, w=640, h=480, fps=25):
    """Return an encoder process. Write to stdin, close it, then check wait()."""
    return subprocess.Popen([
        'ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{w}x{h}', '-r', str(fps), '-i', '-', '-an',
        '-vf', 'scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p',
        '-c:v', 'libx264', '-threads', '3', '-crf', '15', '-preset', 'fast',
        '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
        '-movflags', '+faststart', str(path)
    ], stdin=subprocess.PIPE)
