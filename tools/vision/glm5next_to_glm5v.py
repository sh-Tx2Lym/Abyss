"""tools/vision/glm5next_to_glm5v.py - setup's GLM-5.3-Flash mmproj ("glm5next", glm5next_mmproj.py) with llama.cpp's
own header ("glm5v", llama.cpp's Glm5NextVisionModel conversion, b11870 and later), for the unpatched strata-vision of
build_hip.sh (A39 fork, 2026-12-11).  Tensors are copied as-is; three keys change:
  clip.projector_type glm5next -> glm5v
  clip.vision.ffn_clamp -> clip.vision.swiglu_clamp
  clip.vision.image_{min,max}_tokens -> clip.vision.image_{min,max}_pixels (x (14*2)^2, single-frame pixels)

    python glm5next_to_glm5v.py third_party/llama.cpp-b12977/gguf-py mmproj-GLM-5.3-Flash-F16.gguf \
        mmproj-GLM-5.3-Flash-F16-glm5v.gguf
"""
import sys

sys.path.insert(0, sys.argv[1])
import gguf  # noqa: E402
from gguf import GGUFReader, GGUFWriter, GGUFValueType  # noqa: E402

src, dst = sys.argv[2], sys.argv[3]
r = GGUFReader(src)
w = GGUFWriter(dst, arch="clip")
PPT = (14 * 2) ** 2   # pixels per output token (patch 14, merge 2)

for k, f in r.fields.items():
    if k.startswith("GGUF.") or k == "general.architecture":
        continue
    v = f.contents()
    t = f.types[0]
    if k == "clip.projector_type":
        assert v == "glm5next", v
        w.add_string(k, "glm5v")
    elif k == "clip.vision.ffn_clamp":
        w.add_float32("clip.vision.swiglu_clamp", float(v))
    elif k == "clip.vision.image_min_tokens":
        w.add_uint32("clip.vision.image_min_pixels", int(v) * PPT)
    elif k == "clip.vision.image_max_tokens":
        w.add_uint32("clip.vision.image_max_pixels", int(v) * PPT)
    elif t == GGUFValueType.ARRAY:
        w.add_key_value(k, v, t, sub_type=f.types[1])
    else:
        w.add_key_value(k, v, t)

for t in r.tensors:
    w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, raw_dtype=t.tensor_type)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_ti_data_to_file()
for t in r.tensors:
    w.write_tensor_data(t.data)
w.close()
print("ok", dst, len(r.tensors), "tensors")
