"""Streaming BF16 Agnes -> ModelOpt-layout NVFP4 + FP8. CPU only."""
import argparse
import ctypes as ct
import fcntl
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys
import time

INDEX = "model.safetensors.index.json"
PIN = {"config.json": "b0f1a329df0eee554d0225044a22b46e7d21e6eeeed67c63d1c256aa30b68907",
       INDEX: "2324be9021209de81d8e28e80184622bca2306234179c78aee7534eb55ecea8d"}
BASE = "model.language_model.layers."
NG = BASE + "1.ple.ple_embedding.ngram_embedding"
EX = re.compile(r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$")
WIDTH = {"BF16": 2, "I64": 8, "F32": 4, "F8_E4M3": 1, "U8": 1}
CHUNK = 8 << 20
F = struct.Struct("<f")
D = ct.c_double * 3
VERSION = "agnes-rtn-v1"


def library(threads):
    lib = ct.CDLL(str(Path(__file__).with_name("rtn.so").resolve()))
    p, i, f = ct.c_void_p, ct.c_int, ct.c_float
    for name, args in dict(threads=[i], peak=[p,i], pack4=[p,i,f,p,p,p],
                           setup8=[f], pack8=[p,i,p,p]).items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = f if name == "peak" else None
    lib.threads(threads)
    return lib


def peak(lib, b):
    m = lib.peak(b, len(b)//2)
    if m < 0:
        raise ValueError("nonfinite BF16 input")
    return m


def scale(m, limit):
    return ct.c_float(max(m/limit, 2**-140) if m else 1.).value


def add(stats, name, n, values):
    a = stats.setdefault(name, dict(n=0, energy=0., sse=0., max_abs=0.))
    a["n"] += n
    a["energy"] += values[0]
    a["sse"] += values[1]
    a["max_abs"] = max(a["max_abs"], values[2])
    a["rmse"] = math.sqrt(a["sse"]/a["n"])
    a["relative_l2"] = math.sqrt(a["sse"]/a["energy"]) if a["energy"] else 0.


def header(path):
    with path.open("rb") as fp:
        length, = struct.unpack("<Q", fp.read(8))
        if not 2 <= length <= 100_000_000:
            raise ValueError(path)
        h = json.loads(fp.read(length))
    h.pop("__metadata__", None)
    pos = 0
    for k, t in sorted(h.items(), key=lambda kv: kv[1]["data_offsets"][0]):
        a, b = t["data_offsets"]
        if a != pos or b-a != math.prod(t["shape"])*WIDTH[t["dtype"]]:
            raise ValueError(f"bad offsets {path} {k}")
        pos = b
    if 8+length+pos != path.stat().st_size:
        raise ValueError(f"bad length {path}")
    return 8+length, h


def chunks(t, size=CHUNK):
    path, offset, dtype, shape = t
    left = math.prod(shape)*WIDTH[dtype]
    with path.open("rb") as fp:
        fp.seek(offset)
        while left:
            count = min(size, left)
            b = fp.read(count)
            if len(b) != count:
                raise EOFError(path)
            yield b
            left -= count


def configs(cfg):
    text = cfg["text_config"]
    targets = {}
    ignore = ["lm_head", "model.language_model.embed_tokens", "model.language_model.hyper_connection_mixer*",
              "model.visual*", "mtp*"]
    for i in range(text["num_hidden_layers"]):
        p = BASE + str(i) + "."
        targets[p+"mlp.experts"] = dict(quant_algo="NVFP4", group_size=16)
        attn = "self_attn*" if "global" in text["layer_types"][i] else "linear_attn*"
        ignore.extend(p+x for x in ["attn_hyper_connection*", attn, "mlp.gate",
                                   "mlp.shared_expert*", "mlp.shared_expert_gate", "mlp_hyper_connection*"])
    ignore.extend(NG.split(".ple_embedding")[0]+"."+x for x in ["conv1d", "key_proj", "value_proj"])
    def group(bits, names, **kw):
        spec = dict(dynamic=False, num_bits=bits, type="float", **kw)
        return dict(weights=spec, input_activations=spec, targets=sorted(names))
    groups = dict(group_0=group(4, targets, group_size=16), group_1=group(8, [NG]))
    targets[NG] = dict(quant_algo="FP8")
    producer = dict(name="agnes-rtn", version="1.0")
    q = dict(quant_algo="MIXED_PRECISION", quantized_layers=targets)
    cfg["quantization_config"] = dict(**q, producer=producer, quant_method="modelopt",
                                      config_groups=groups, ignore=sorted(ignore))
    hf = dict(producer=producer, quantization=dict(**q, kv_cache_quant_algo=None, exclude_modules=sorted(ignore)))
    return cfg, hf


def plan(w):
    groups = {}
    for k, filename in w.items():
        m = EX.fullmatch(k)
        if m:
            key = f"expert-{int(m[1]):03}"
        elif k.startswith(NG+".shard_"):
            key = "ngram-"+filename
        else:
            key = "copy-"+filename
        groups.setdefault(key, []).append(k)
    return [(key, sorted(groups[key])) for key in sorted(groups)]


def specs(kind, keys, inv, text, put_scale):
    for k in keys:
        _, _, dtype, shape = inv[k]
        if kind == "copy":
            yield k, dtype, shape
        elif kind == "ngram":
            if dtype != "BF16" or len(shape) != 2 or shape[1] != 128:
                raise ValueError((k,dtype,shape))
            yield k, "F8_E4M3", shape
        else:
            count, h, d = (text[x] for x in ["num_experts","hidden_size","moe_intermediate_size"])
            gate = k.endswith("gate_up_proj")
            rows, cols = (d,h) if gate else (h,d)
            if dtype != "BF16" or shape != [count, rows*(2 if gate else 1), cols] or cols%16:
                raise ValueError((k,dtype,shape))
            for e in range(count):
                for proj in (["gate_proj","up_proj"] if gate else ["down_proj"]):
                    prefix = f"{k.rsplit('.',1)[0]}.{e}.{proj}."
                    yield prefix+"weight", "U8", [rows,cols//2]
                    yield prefix+"weight_scale", "F8_E4M3", [rows,cols//16]
                    yield prefix+"weight_scale_2", "F32", []
                    yield prefix+"input_scale", "F32", []
    if put_scale:
        yield NG+".weight_scale", "F32", [1]


def make_header(items, tag):
    h = {"__metadata__": {"format":"pt", "source":tag}}
    offset = 0
    for name, dtype, shape in items:
        end = offset + math.prod(shape)*WIDTH[dtype]
        h[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset,end])
        offset = end
    raw = json.dumps(h, separators=(",",":")).encode()
    raw += b" "*(-len(raw)%8)
    return struct.pack("<Q",len(raw))+raw, offset


def emit(lib, fp, kind, keys, inv, multiplier, put_scale):
    stats = {}
    val = D()
    if kind == "ngram":
        lib.setup8(multiplier)
    for k in keys:
        t = inv[k]
        if kind == "copy":
            for b in chunks(t):
                fp.write(b)
        elif kind == "ngram":
            for b in chunks(t):
                n = len(b)//2
                q = ct.create_string_buffer(n)
                lib.pack8(b,n,q,val)
                fp.write(q)
                add(stats,"ngram",n,val)
        else:
            projections = ["gate","up"] if k.endswith("gate_up_proj") else ["down"]
            expert_bytes = math.prod(t[3][1:])*2
            n = expert_bytes//(2*len(projections))
            q, s = ct.create_string_buffer(n//2), ct.create_string_buffer(n//16)
            for b in chunks(t, expert_bytes):
                s2 = scale(peak(lib,b), 6*448)
                ptr = ct.cast(ct.c_char_p(b),ct.c_void_p).value
                for idx, proj in enumerate(projections):
                    lib.pack4(ptr+idx*n*2,n,s2,q,s,val)
                    fp.write(q)
                    fp.write(s)
                    fp.write(F.pack(s2))
                    fp.write(F.pack(1.))
                    add(stats,proj,n,val)
    if put_scale:
        fp.write(F.pack(multiplier))
    return stats


def atomic(path, data):
    if not isinstance(data, bytes):
        data = (json.dumps(data,indent=2,allow_nan=False)+"\n").encode()
    tmp = path.with_suffix(path.suffix+".partial")
    tmp.write_bytes(data)
    tmp.replace(path)


def stamp(path):
    s = path.stat()
    return [path.name,s.st_size,s.st_mtime_ns,s.st_ino]


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()


def inventory(src,w):
    inv, stamps = {}, {}
    for filename in sorted(set(w.values())):
        path = src/filename
        if not path.exists():
            continue
        stamps[filename] = stamp(path)
        start, h = header(path)
        if set(h) != {k for k,v in w.items() if v == filename}:
            raise ValueError(f"index mismatch {filename}")
        for k,t in h.items():
            inv[k] = path, start+t["data_offsets"][0], t["dtype"], t["shape"]
    return inv, stamps

def run(src, out, cfg, index, lib):
    w = index["weight_map"]
    groups = plan(w)
    inv, stamps = inventory(src,w)
    state = out/".rtn"
    state.mkdir(exist_ok=True)
    ng = [k for key,keys in groups if key.startswith("ngram-") for k in keys]
    mult = None
    if ng and all(k in inv for k in ng):
        ngkey = digest([VERSION, sorted({w[k] for k in ng}), [stamps[w[k]] for k in ng]])
        cache = state/"ngram.json"
        info = json.loads(cache.read_bytes()) if cache.exists() else {}
        if info.get("tag") == ngkey:
            mult = info["scale"]
        else:
            print("scanning ngram peak",flush=True)
            mult = scale(max(peak(lib,b) for k in ng for b in chunks(inv[k])),448)
            atomic(cache,dict(tag=ngkey,scale=mult))
    pending, mapping, total, report = [], {}, 0, {}
    for i,(key,keys) in enumerate(groups,1):
        kind = key.split("-")[0]
        if any(k not in inv for k in keys) or (kind == "ngram" and mult is None):
            pending.append(key)
            continue
        put_scale = kind == "ngram" and ng[0] in keys
        deps = [stamps[f] for f in sorted({w[k] for k in keys})]
        tag = digest([VERSION,key,deps,mult if kind=="ngram" else None])
        items = list(specs(kind,keys,inv,cfg["text_config"],put_scale))
        head, size = make_header(items,tag)
        path = out/f"model-{i:05}-of-{len(groups):05}.safetensors"
        receipt = state/(key+".json")
        if len(head)+size >= 4_400_000_000:
            raise ValueError(f"oversized shard {key}")
        saved = json.loads(receipt.read_bytes()) if receipt.exists() else {}
        if path.exists() and saved.get("stamp")==stamp(path) and saved.get("tag")==tag:
            with path.open("rb") as fp:
                if fp.read(len(head)) != head or path.stat().st_size != len(head)+size:
                    raise ValueError(f"bad resumed header: {path}")
            stats = saved["stats"]
        else:
            if (out/INDEX).exists():
                raise ValueError("published checkpoint changed, use a new output directory")
            start = time.monotonic()
            tmp = path.with_suffix(".safetensors.partial")
            with tmp.open("wb") as fp:
                fp.write(head)
                stats = emit(lib,fp,kind,keys,inv,mult,put_scale)
                if fp.tell() != len(head)+size:
                    raise ValueError(f"bad output length {path}")
            header(tmp)
            tmp.replace(path)
            atomic(receipt,dict(tag=tag,stamp=stamp(path),stats=stats))
            print(key, size, f"{time.monotonic()-start:.2f}s",
                  {k:round(v["relative_l2"],6) for k,v in stats.items()},flush=True)
        for k,v in stats.items():
            add(report,k,v["n"],[v["energy"],v["sse"],v["max_abs"]])
        mapping.update((k,path.name) for k,_,_ in items)
        total += size
    if any(stamp(src/f) != old for f,old in stamps.items()):
        raise ValueError("input changed during conversion, rerun")
    summary = dict(version=VERSION, pending=pending, bytes=total, tensors=len(mapping),
                   input_scale=1., ngram_scale=mult, stats=report)
    atomic(state/"summary.json",summary)
    print(f"{len(groups)-len(pending)}/{len(groups)} groups, {total} bytes, {len(mapping)} tensors")
    if pending:
        print("waiting for",sorted(set(w.values())-set(stamps)))
        return 2
    if sum(math.prod(t[3])*WIDTH[t[2]] for t in inv.values()) != index["metadata"]["total_size"]:
        raise ValueError("source total_size mismatch")
    if (out/INDEX).exists():
        return 0
    cfg, hf = configs(cfg)
    atomic(out/"config.json",cfg)
    atomic(out/"hf_quant_config.json",hf)
    for name in ["tiktoken.model","tokenizer_config.json","generation_config.json","tokenizer.json",
                 "preprocessor_config.json","processor_config.json","video_preprocessor_config.json",
                 "chat_template.jinja","special_tokens_map.json","LICENSE"]:
        if (src/name).is_file():
            atomic(out/name,(src/name).read_bytes())
    atomic(out/INDEX,dict(metadata=dict(total_size=total),weight_map=mapping))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--threads",type=int,default=6,choices=range(1,7))
    args = ap.parse_args()
    src,out = args.src.resolve(),args.out.resolve()
    docs = {}
    for name,expected in PIN.items():
        b = (src/name).read_bytes()
        if hashlib.sha256(b).hexdigest()!=expected:
            raise ValueError(f"{name} differs from pinned revision")
        docs[name] = json.loads(b)
    out.mkdir(parents=True,exist_ok=True)
    if out == src or (not (out/".rtn").exists() and any(out.iterdir())):
        raise ValueError("use a dedicated empty output directory")
    (out/".rtn").mkdir(exist_ok=True)
    with (out/".rtn"/"lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        return run(src,out,docs["config.json"],docs[INDEX],library(args.threads))


if __name__=="__main__":
    sys.exit(main())
