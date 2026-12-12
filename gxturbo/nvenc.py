"""gxturbo.nvenc — Ward-A debt 'encoder hook': GPU encoding for GX films.

The wall (measured, tick-economy sprint): at 1080p the engine's readback +
CPU x264 costs ~80 ms/frame. ManimGX's render() has the honest escape hatch:
    scene.render(video=None, frames=sink)
With video=None the built-in x264 never runs; the sink asks each Frame for
its pixels (RGBA bytes, drawn on demand) and pipes them straight into
ffmpeg's NVENC (h264_nvenc) — the T4 has a dedicated hardware encoder that
costs the GPU's 3D units nothing.

    from gxturbo.nvenc import NvencSink
    sink = NvencSink("/content/out.mp4")
    Scene().render(video=None, frames=sink)
    sink.close()                       # ALWAYS: flushes + waits for ffmpeg

A writer thread overlaps the GPU draw of frame N+1 with the encode of frame
N (a serial sink would stall the pipeline). If h264_nvenc is missing the
sink falls back to libx264 ultrafast and says so on stdout.
"""
from __future__ import annotations

import queue
import shutil
import subprocess
import threading

__all__ = ["NvencSink"]


def _has_nvenc(ffmpeg: str) -> bool:
    """TRAP (measured): `-encoders` lists h264_nvenc even on GPU-less boxes,
    then dies at open ('Cannot load libcuda.so.1'). Only a real tiny encode
    proves the hardware is there."""
    try:
        r = subprocess.run(
            [ffmpeg, "-v", "error", "-f", "lavfi",
             "-i", "color=black:s=256x256:d=0.1:r=24",
             "-c:v", "h264_nvenc", "-f", "null", "-"],
            capture_output=True, text=True, timeout=60)
        return r.returncode == 0
    except Exception:
        return False


class NvencSink:
    def __init__(self, out, fps=None, size=None, cq=23, preset="p4",
                 ffmpeg="ffmpeg", depth=8):
        """out: mp4 path. fps/size default to manimgx config at first frame.
        cq: NVENC constant quality (lower = better). depth: queued frames."""
        self.out = str(out)
        self.fps, self.size = fps, size
        self.cq, self.preset, self.ffmpeg = cq, preset, ffmpeg
        self.proc = None
        self.frames_in = 0
        self.codec = None
        self._q: queue.Queue = queue.Queue(maxsize=depth)
        self._thread = None
        self._err = None

    # ── lazy start: width/height known only once config is final ──────────
    def _start(self):
        if self.fps is None or self.size is None:
            import manimgx as m
            self.fps = self.fps or int(m.config.frame_rate)
            self.size = self.size or (int(m.config.pixel_width),
                                      int(m.config.pixel_height))
        w, h = self.size
        if shutil.which(self.ffmpeg) is None:
            raise RuntimeError("ffmpeg not found for NvencSink")
        self.codec = "h264_nvenc" if _has_nvenc(self.ffmpeg) else "libx264"
        enc = (["-c:v", "h264_nvenc", "-preset", self.preset,
                "-rc", "vbr", "-cq", str(self.cq)]
               if self.codec == "h264_nvenc" else
               ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "23"])
        if self.codec != "h264_nvenc":
            print("[nvenc] h264_nvenc unavailable -> libx264 ultrafast fallback",
                  flush=True)
        cmd = [self.ffmpeg, "-y", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}",
               "-r", str(self.fps), "-i", "-",
               *enc, "-pix_fmt", "yuv420p", "-movflags", "+faststart",
               self.out]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self._thread = threading.Thread(target=self._writer, daemon=True)
        self._thread.start()

    def _writer(self):
        while True:
            item = self._q.get()
            if item is None:
                return
            px, repeat = item
            try:
                for _ in range(repeat):
                    self.proc.stdin.write(px)
            except Exception as e:      # ffmpeg died: surface it on close()
                self._err = e
                return

    # ── the FrameSink protocol: called with every Frame of the film ───────
    def __call__(self, frame):
        if self.proc is None:
            self._start()
        if self._err is not None:
            raise RuntimeError(f"NvencSink writer failed: {self._err}")
        self._q.put((frame.pixels(), frame.repeat))
        self.frames_in += frame.repeat

    def close(self):
        """Flush the queue, close ffmpeg, verify it exited cleanly."""
        if self.proc is None:
            return
        self._q.put(None)
        self._thread.join(timeout=600)
        self.proc.stdin.close()
        rc = self.proc.wait(timeout=600)
        if self._err is not None or rc != 0:
            raise RuntimeError(f"NvencSink: ffmpeg rc={rc} err={self._err}")
        print(f"[nvenc] {self.out}: {self.frames_in} frames via {self.codec}",
              flush=True)
