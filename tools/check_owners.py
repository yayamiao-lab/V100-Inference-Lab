"""Exercise the Maya FITQ descriptor ownership hand-off using the actual member declarations.

Requires a Maya source tree, Python 3.10+ and a C++20 compiler. No GPU or weights.
This isolates vector publication, not the entire loader. Use --tsan on supported hosts.
"""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile


CODE = r"""
#include "ds4_fitq_format.hpp"
#include <barrier>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <vector>
namespace fq = maya::ds4::fitq;
struct Owners {
@FIELDS@
    void publish(std::unique_ptr<fq::FitqMatDesc> desc) {
@PUBLISH@
    }
};
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    const int n = std::atoi(argv[1]);
    constexpr int count = 512;
    Owners state;
    state.fitq_descs.reserve(n * count);
    std::vector<fq::FitqMatDesc *> refs(n * count);
    std::barrier<> step(n);
    std::vector<std::thread> threads;
    for (int t = 0; t < n; ++t) {
        threads.emplace_back([&, t] {
            for (int i = 0; i < count; ++i) {
                auto d = std::make_unique<fq::FitqMatDesc>();
                refs[t * count + i] = d.get();
                step.arrive_and_wait();
                state.publish(std::move(d));
            }
        });
    }
    for (auto &thread : threads) thread.join();
    std::unordered_set<fq::FitqMatDesc *> live;
    for (auto &p : state.fitq_descs) live.insert(p.get());
    int absent = 0;
    for (auto *p : refs) absent += !live.contains(p);
    std::cout << n << " threads, missing " << absent << " of " << refs.size() << std::endl;
    return absent != 0;
}
"""


def harness(source):
    fields, handoff = [], []
    for row in source.splitlines():
        line = row.strip()
        if "fitq_descs" not in line or line.startswith("//"):
            continue
        if line.startswith(("std::vector<", "std::mutex ")):
            fields.append(row)
        elif line.startswith(("std::lock_guard<", "fitq_descs.push_back(")):
            handoff.append(row)
        else:
            raise ValueError("Unrecognized descriptor ownership code. Review the source before continuing.")
    if len(fields) != len(handoff) or len(fields) not in (1, 2) or "push_back" not in handoff[-1]:
        raise ValueError("Expected one ownership transfer and an optional lock")
    return CODE.replace("@FIELDS@", "\n".join(fields)).replace("@PUBLISH@", "\n".join(handoff))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maya", type=Path)
    parser.add_argument("--tsan", action="store_true")
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.repeat <= 100:
        parser.error("--repeat must be 1 to 100")
    root = args.maya.resolve() / "src" / "ds4"
    code = harness((root / "ds4_model.cu").read_text(encoding="utf8"))
    failed = False
    with tempfile.TemporaryDirectory() as folder:
        binary = Path(folder) / "owners"
        options = ["-fsanitize=thread", "-no-pie", "-g"] if args.tsan else []
        cmd = [os.getenv("CXX", "g++"), "-std=c++20", "-pthread", "-O2", "-I", str(root),
               *options, "-x", "c++", "-", "-o", str(binary)]
        subprocess.run(cmd, input=code, text=True, check=True)
        for threads in ([4] if args.tsan else [1, 2, 4]):
            for _ in range(args.repeat):
                result = subprocess.run([str(binary), str(threads)], timeout=30)
                if result.returncode not in (0, 1):
                    raise SystemExit(f"Compiler runtime or sanitizer exit {result.returncode}. Inspect stderr.")
                failed |= bool(result.returncode)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
