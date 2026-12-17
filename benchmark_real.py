import time
import numpy as np
import onnxruntime as ort
import cv2

options = ort.SessionOptions()
options.intra_op_num_threads = 8
options.inter_op_num_threads = 1
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

session = ort.InferenceSession(
    "models/best.onnx",
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

image = cv2.imread("clash_screen.png")
image = cv2.resize(image, (416, 416))
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image = image.transpose(2, 0, 1)
image = np.expand_dims(image, axis=0).astype(np.float32) / 255.0

input_name = session.get_inputs()[0].name

for _ in range(15):
    session.run(None, {input_name: image})

times = []

for _ in range(100):
    start = time.perf_counter()
    session.run(None, {input_name: image})
    times.append((time.perf_counter() - start) * 1000)

print("Average:", round(np.mean(times), 2), "ms")
print("Median:", round(np.median(times), 2), "ms")
print("P95:", round(np.percentile(times, 95), 2), "ms")