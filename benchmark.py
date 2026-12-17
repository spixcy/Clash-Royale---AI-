
import time
import json
import numpy as np
import onnxruntime as ort

MODEL = "models/best.onnx"

def benchmark(provider, profile=False):
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_profiling = profile

    session = ort.InferenceSession(
        MODEL,
        sess_options=options,
        providers=provider
    )

    input_info = session.get_inputs()[0]
    x = np.random.rand(1, 3, 416, 416).astype(np.float32)

    # Warmup
    for _ in range(10):
        session.run(None, {input_info.name: x})

    # Benchmark
    timings = []

    for _ in range(50):
        start = time.perf_counter()
        session.run(None, {input_info.name: x})
        timings.append((time.perf_counter() - start) * 1000)

    timings.sort()

    print("\nProviders:", session.get_providers())
    print("Average:", round(sum(timings) / len(timings), 2), "ms")
    print("Median:", round(timings[25], 2), "ms")
    print("P95:", round(timings[47], 2), "ms")

    if profile:
        path = session.end_profiling()

        with open(path, "r") as f:
            events = json.load(f)

        counts = {}

        for event in events:
            provider_name = event.get("args", {}).get("provider")
            if provider_name:
                counts[provider_name] = counts.get(provider_name, 0) + 1

        print("Node execution providers:", counts)

    return sum(timings) / len(timings)


print("===== ONNX CPU BENCHMARK =====")
cpu_time = benchmark(["CPUExecutionProvider"])

print("\n===== ONNX DIRECTML BENCHMARK =====")
dml_time = benchmark(
    ["DmlExecutionProvider", "CPUExecutionProvider"],
    profile=True
)

print("\n===== RESULTS =====")
print("CPU:", round(cpu_time, 2), "ms")
print("DirectML:", round(dml_time, 2), "ms")
print("Speed ratio:", round(cpu_time / dml_time, 2), "x")
