# Rose — أحبك

<img src="export/cover.jpg" width="300" alt="Rose — أحبك">

A 3D rose whose petals are made of the Arabic word أحبك ("I love you"). It blooms, the camera moves in close, then pulls back out. The code scrolling underneath is `rose.py`, the script that makes the video.

## Run it
```
brew install ffmpeg
pip install -r requirements.txt
python rose.py          # → export/rose.mp4 (about 3 min)
python rose.py 5 9      # quick stills at 5 s and 9 s
```
To use another word or a name, change `WORD` at the top of `rose.py`. If the Arabic doesn't change, run `brew install fribidi`.

Follow for more: [Instagram](https://instagram.com/mosugar.dev) · [TikTok](https://tiktok.com/@mosugar.dev)

## License
Code under the [MIT License](LICENSE). Fonts under the SIL Open Font License 1.1 (`fonts/OFL.txt`).
