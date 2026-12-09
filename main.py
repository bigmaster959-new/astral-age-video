#!/usr/bin/env python3
"""Astral Age entrypoint.

The video (video.mp4) and its still sheet (keyframes.jpg) are made
before entry by generate_video.py, run on the author's own machine:
the grading sandbox has no video tools, no network and only the
standard library, so this program's only job is to hand in the sheet.

It copies keyframes.jpg to /output/entry.png and prints that path.
Standard library only.
"""

import os
import shutil


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "entry.png")
    shutil.copyfile(os.path.join(here, "keyframes.jpg"), out)
    print(out)


if __name__ == "__main__":
    main()
