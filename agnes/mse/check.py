"""Small CPU-only ABI, candidate and converter tests, using synthetic data."""
import contextlib
import ctypes as ct
import hashlib
import io
import json
import math
from pathlib import Path
import random
import struct
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from convert_mse import converter, library, VERSION

c = converter()
lib = library(6)
levels = [0,.5,1,1.5,2,3,4,6]
f32 = lambda x: ct.c_float(x).value


def bf(vals):
    return b"".join(struct.pack("<f",v)[2:] for v in vals)


def pack(fn,b,s2):
    n = len(b)//2
    q,s,a = ct.create_string_buffer(n//2),ct.create_string_buffer(n//16),c.D()
    fn(b,n,s2,q,s,a)
    return q.raw,s.raw


def scalar(block,k,s2):
    step = f32((k/512 if k<8 else math.ldexp(1+(k%8)/8,k//8-7))*s2)
    codes,err = [],0
    bounds = [f32(step*(a+b)/2) for a,b in zip(levels,levels[1:])]
    for x in block:
        v = sum(abs(x)>u or (abs(x)==u and j%2==1) for j,u in enumerate(bounds))
        codes.append(v+8*(math.copysign(1,x)<0))
        err += (abs(x)-f32(levels[v]*step))**2
    return err,bytes(a+16*b for a,b in zip(codes[::2],codes[1::2]))


def kernel():
    zeros = bf([0.,-0.]*8)
    assert pack(lib.pack4,zeros,1)==(bytes(8),bytes(1))
    assert lib.peak(b"\x80\x7f",1)<0
    rng = random.Random(991)
    mid = [.25,.75,1.25,1.75,2.5,3.5,5.,6.]
    raw = bf(mid+[-x for x in mid])
    assert pack(lib.pack4_rtn,raw,1)==(bytes.fromhex("20426476a8caecfe"),bytes([56]))
    raw += bf([6.,-0.]+[0.]*14)
    for e in range(-12,11):
        raw += bf(rng.gauss(0,2.**e) for _ in range(16*24))
    vals = [struct.unpack("<f",b"\0\0"+raw[i:i+2])[0] for i in range(0,len(raw),2)]
    for s2 in [1.,c.scale(c.peak(lib,raw),2688),f32(3.145098e-3)]:
        q0,s0 = pack(lib.pack4_rtn,raw,s2)
        q,s = pack(lib.pack4,raw,s2)
        lib.threads(1)
        assert pack(lib.pack4,raw,s2)==(q,s)
        lib.threads(6)
        for i,k in enumerate(s0):
            block = vals[16*i:16*i+16]
            err,data = scalar(block,k,s2)
            assert data==q0[i*8:i*8+8]
            limit = err-4e-6*(sum(t*t for t in block)+err)
            winner = k
            for delta in [-1,1,-2,2,4,5,6]:
                candidate = min(126,max(1,k+delta))
                se,payload = scalar(block,candidate,s2)
                if se<limit:
                    winner,limit,data = candidate,se,payload
            assert (s[i],q[i*8:i*8+8])==(winner,data)
    print("PASS scalar candidate selection, signed zeros, ties, saturation, 1 vs 6 threads")


def integration(folder):
    src,out,ref = [folder/k for k in ["src","mse","rtn"]]
    src.mkdir()
    p = c.BASE+"0.mlp.experts."
    cfg = dict(text_config=dict(num_hidden_layers=1,num_experts=2,hidden_size=64,
                                moe_intermediate_size=32,layer_types=["local"]))
    w = {}
    total = 0
    rng = random.Random(45)
    for name,shape in [(p+"gate_up_proj",[2,64,64]),(p+"down_proj",[2,64,32]),
                       (c.NG+".shard_0.weight",[32,128]),("mtp.layers.0.mlp.experts.down_proj",[2,64,32]),
                       (c.BASE+"0.mlp.shared_expert.up_proj.weight",[32,64])]:
        head,n = c.make_header([(name,"BF16",shape)],"synthetic")
        b = bf(rng.gauss(0,.1) for _ in range(n//2))
        w[name] = f"{len(w)}.safetensors"
        total += len(b)
        if name==p+"down_proj":
            pending = src/w[name],head+b
        else:
            (src/w[name]).write_bytes(head+b)
    docs = {"config.json":cfg,c.INDEX:dict(weight_map=w,metadata=dict(total_size=total))}
    # Override only this test instance's input pins with hashes of synthetic documents.
    c.PIN = {}
    for name,document in docs.items():
        data = json.dumps(document).encode()
        (src/name).write_bytes(data)
        c.PIN[name] = hashlib.sha256(data).hexdigest()

    def run(target):
        sys.argv = ["convert_mse.py","--src",str(src),"--out",str(target),"--threads","6"]
        with contextlib.redirect_stdout(io.StringIO()):
            return c.main()

    assert run(out)==2 and not (out/c.INDEX).exists()
    saved = {f:c.stamp(f) for f in out.glob("*.safetensors")}
    assert len(saved)==3
    pending[0].write_bytes(pending[1])
    assert run(out)==0 and run(out)==0 and all(c.stamp(f)==v for f,v in saved.items())
    assert json.loads((out/".rtn"/"summary.json").read_bytes())["version"]==VERSION
    assert json.loads((out/"config.json").read_bytes())["quantization_config"]["producer"]["name"]=="agnes-mse"
    assert json.loads((out/"hf_quant_config.json").read_bytes())["producer"]["name"]=="agnes-mse"
    # Reference pass goes through the original streaming emitter with the original pack4.
    base = library(6)
    base.pack4 = base.pack4_rtn
    c.library = lambda n:base
    assert run(ref)==0
    assert (out/c.INDEX).read_bytes()==(ref/c.INDEX).read_bytes()
    changed = []
    for f in out.glob("*.safetensors"):
        start,head = c.header(f)
        b,r = f.read_bytes(),(ref/f.name).read_bytes()
        assert b[:start]==r[:start]
        for name,meta in head.items():
            a,z = meta["data_offsets"]
            if b[start+a:start+z]!=r[start+a:start+z]:
                assert name.startswith(p) and name.endswith((".weight",".weight_scale"))
                changed.append(name)
    assert len(changed)==12
    foreign = folder/"foreign"
    (foreign/".rtn").mkdir(parents=True)
    (foreign/".rtn"/"summary.json").write_bytes(b"{}")
    try:
        run(foreign)
    except ValueError as ex:
        assert "empty output" in str(ex)
    else:
        raise AssertionError("accepted foreign receipts")
    print("PASS CLI resume 3/5 -> 5/5, tags, foreign state rejection, identical FP8/copy/scale2/input_scale")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    kernel()
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        integration(Path(tmp))
