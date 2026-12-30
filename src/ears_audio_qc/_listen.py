"""Sound recognition job: names what is heard, window by window, with an AudioSet tagger (527 everyday sounds).

Standalone like _jobs.py (no imports from the ears_audio_qc package), so it can run under any Python that has torch
and transformers, set with EARS_LISTEN_PYTHON. Writes raw scores only; the reading of them is in listen.py.

    python _listen.py tag  <wav16k_mono> <out.json> [--spans spans.json] [--model MIT/ast-...] [--device auto]
    python _listen.py find <wav48k_mono> <out.npz> <phrases.json> [--model facebook/pe-a-frame-small] [--device auto]
"""
import json
import sys
import wave

MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
FINDER = "facebook/pe-a-frame-small"
SHORT, LONG = 2.0, 10.0  # seconds: short windows place a sound, long windows hear the scene
KEEP = 0.03              # scores below this are noise and are not written


def _device(want):
    import torch

    return ("cuda" if torch.cuda.is_available() else "cpu") if want == "auto" else want


def _load(cls, model, **kw):
    """Use the copy on disk when there is one; download only when there is none."""
    try:
        return cls.from_pretrained(model, local_files_only=True, **kw)
    except Exception:
        return cls.from_pretrained(model, **kw)


def _read(wav, rate):
    import numpy as np

    with wave.open(wav, "rb") as w:
        if not (w.getframerate() == rate and w.getnchannels() == 1 and w.getsampwidth() == 2):
            raise SystemExit(f"this job needs a {rate} Hz mono 16-bit WAV")
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def find(wav, out, phrases, model=FINDER, device="auto"):
    """Score every phrase against every 40 ms of the sound with PE-A-Frame. Writes logits [phrase, frame]."""
    import numpy as np
    import torch
    from transformers import AutoTokenizer, PeAudioFrameLevelModel

    with open(phrases, encoding="utf-8") as f:
        texts = json.load(f)
    x, hop, dev = _read(wav, 48000), 1920, _device(device)
    half = dev == "cuda"
    net = _load(PeAudioFrameLevelModel, model, dtype=torch.float16 if half else torch.float32).eval().to(dev)
    tok = _load(AutoTokenizer, model)
    n, win, step, edge = max(1, len(x) // hop), 75 * hop, 60 * hop, 7  # 3 s windows, 0.6 s overlap
    res = np.full((len(texts), n + 80), -20.0, np.float32)
    with torch.no_grad():
        emb = []
        for i in range(0, len(texts), 64):
            t = tok(texts[i:i + 64], return_tensors="pt", padding=True).to(dev)
            emb.append(net.text_audio_head(net.text_model(**t, output_hidden_states=True).hidden_states[-1][:, 0]))
        emb = torch.cat(emb)
        starts = list(range(0, max(1, len(x) - hop), step))
        for k in range(0, len(starts), 16):
            some = starts[k:k + 16]
            c = np.stack([np.pad(x[a:a + win], (0, win - len(x[a:a + win]))) for a in some])[:, None]
            c = torch.from_numpy(c).to(dev)
            e = net.get_audio_embeds(c.half() if half else c, None)
            s = ((e @ emb.T) * net.text_audio_logit_scale + net.text_audio_logit_bias).float().cpu().numpy()
            for a, q in zip(some, s):
                i, lo = a // hop, 0 if a == 0 else edge
                res[:, i + lo:i + len(q)] = q[lo:].T
    text = emb.float()
    text = (text / text.norm(dim=-1, keepdim=True).clamp_min(1e-9)).cpu().numpy()  # tells same-meaning phrases apart
    np.savez_compressed(out, logits=res[:, :n], text=text, fps=25.0, device=dev, model=model)


def tag(wav, out, spans=None, model=MODEL, device="auto"):
    import numpy as np
    import torch
    from transformers import ASTFeatureExtractor, ASTForAudioClassification

    x, dev = _read(wav, 16000), _device(device)
    fe, net = _load(ASTFeatureExtractor, model), _load(ASTForAudioClassification, model).eval().to(dev)
    names = net.config.id2label

    def score(clips):
        res = []
        for i in range(0, len(clips), 16):
            b = fe([c if len(c) >= 1600 else np.pad(c, (0, 1600 - len(c))) for c in clips[i:i + 16]],
                   sampling_rate=16000, return_tensors="pt").input_values.to(dev)
            with torch.no_grad():
                p = torch.sigmoid(net(b).logits).float().cpu().numpy()
            res += [{names[int(j)]: round(float(q[j]), 3) for j in np.where(q >= KEEP)[0]} for q in p]
        return res

    def prep(a, b, level=True):
        c = x[int(a * 16000):int(b * 16000)]
        pk = float(np.abs(c).max()) if len(c) else 0.0
        return c * (0.5 / pk) if level and pk > 0.003 else c  # quiet sounds are lifted, true silence is not

    dur = len(x) / 16000
    result = {"model": model, "device": dev, "duration": round(dur, 3)}
    for key, win, hop in (("short", SHORT, SHORT / 2), ("long", LONG, LONG / 2)):
        t = [i * hop for i in range(max(1, int(np.ceil((dur - win) / hop)) + 1))]
        clips = [prep(a, a + win) for a in t]
        rms = [float(np.sqrt((x[int(a * 16000):int((a + win) * 16000)] ** 2).mean() + 1e-12)) for a in t]
        result[key] = [{"start": round(a, 2), "end": round(min(dur, a + win), 2),
                        "db": round(20 * float(np.log10(r)), 1), "tags": s}
                       for a, r, s in zip(t, rms, score(clips))]
    if spans:
        with open(spans, encoding="utf-8") as f:
            sp = json.load(f)
        clips = []
        for a, b in sp:
            c = prep(a, b)
            clips.append(np.tile(c, int(np.ceil(5 * 16000 / max(1, len(c)))))[:max(len(c), 5 * 16000)])
        result["spans"] = [{"start": a, "end": b, "tags": s} for (a, b), s in zip(sp, score(clips))]
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)


def probe():
    out = {}
    for mod in ("torch", "transformers"):
        try:
            out[mod] = getattr(__import__(mod), "__version__", "installed")
        except Exception:
            out[mod] = None
    try:
        from transformers import PeAudioFrameLevelModel  # noqa: F401

        out["finder"] = True
    except Exception:
        out["finder"] = False
    print(json.dumps(out))


def _opt(a, flag, default=None):
    return a[a.index(flag) + 1] if flag in a else default


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "tag":
        tag(a[1], a[2], _opt(a, "--spans"), _opt(a, "--model", MODEL), _opt(a, "--device", "auto"))
    elif a and a[0] == "find":
        find(a[1], a[2], a[3], _opt(a, "--model", FINDER), _opt(a, "--device", "auto"))
    elif a and a[0] == "probe":
        probe()
    else:
        raise SystemExit(__doc__)
