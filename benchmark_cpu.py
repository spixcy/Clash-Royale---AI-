
import time
import numpy as np
import onnxruntime as ort

MODEL = "models/best.onnx"

for threads in [4, 6, 8]:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    session = ort.InferenceSession(
        MODEL,
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    name = session.get_inputs()[0].name
    x = np.random.rand(1, 3, 416, 416).astype(np.float32)

    for _ in range(15):
        session.run(None, {name: x})

    times = []

    for _ in range(100):
        start = time.perf_counter()
        session.run(None, {name: x})
        times.append((time.perf_counter() - start) * 1000)

    print(
        f"Threads: {threads} | "
        f"Average: {np.mean(times):.2f} ms | "
        f"Median: {np.median(times):.2f} ms"
    )
