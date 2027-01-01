"""Agnes NVFP4 SSE selector. Keep quant/convert.py in charge of streaming and resume."""
import ctypes as ct
import hashlib
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VERSION = "agnes-mse-v1"
CONVERTER = ROOT.parent / "quant" / "convert.py"
CONVERTER_SHA = "f49024b5c71aaab1bd13dd311d200cce166579a9dd273dab5e54b27652b801f4"


def library(threads):
    lib = ct.CDLL(str(ROOT / "mse.so"))
    p, i, f = ct.c_void_p, ct.c_int, ct.c_float
    for name, args in dict(threads=[i], peak=[p,i], pack4=[p,i,f,p,p,p],
                           pack4_rtn=[p,i,f,p,p,p], setup8=[f], pack8=[p,i,p,p]).items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = f if name == "peak" else None
    lib.threads(threads)
    return lib


def converter():
    source = CONVERTER.read_bytes()
    if hashlib.sha256(source).hexdigest() != CONVERTER_SHA:
        raise RuntimeError("quant/convert.py changed, review before updating the pin")
    spec = importlib.util.spec_from_file_location("agnes_quant", CONVERTER)
    c = importlib.util.module_from_spec(spec)
    exec(compile(source, str(CONVERTER), "exec"), c.__dict__)
    original_configs, original_run = c.configs, c.run

    def configs(cfg):
        cfg, hf = original_configs(cfg)
        producer = dict(name="agnes-mse", version="1.0")
        cfg["quantization_config"]["producer"] = hf["producer"] = producer
        return cfg, hf

    def run(src, out, cfg, index, lib):
        # Original main holds the output lock here. Refuse to reuse RTN receipts.
        state = out / ".rtn"
        marker = state / "selector.json"
        identity = dict(version=VERSION, converter_sha256=CONVERTER_SHA)
        if marker.exists():
            if c.json.loads(marker.read_bytes()) != identity:
                raise ValueError("selector mismatch, use a fresh output directory")
        else:
            if any(p.name != ".rtn" for p in out.iterdir()) or any(
                    p.name != "lock" for p in state.iterdir()):
                raise ValueError("use an empty output directory for MSE")
            c.atomic(marker, identity)
        return original_run(src, out, cfg, index, lib)

    c.__doc__, c.VERSION, c.library, c.configs, c.run = __doc__, VERSION, library, configs, run
    return c


if __name__ == "__main__":
    raise SystemExit(converter().main())
