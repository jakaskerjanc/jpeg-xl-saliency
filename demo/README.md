# Progressive demo

Requires libjxl >=0.13 `djxl`.

```bash
python demo/render_progressive.py in.jxl demo/orig
jxl-saliency in.jxl reordered.jxl
python demo/render_progressive.py reordered.jxl demo/reordered
python -m http.server -d demo   # open http://localhost:8000
```

Drag the slider to compare how the salient region sharpens per byte-prefix.
