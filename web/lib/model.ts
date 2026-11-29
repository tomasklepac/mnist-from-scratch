import type { InferenceSession } from "onnxruntime-web";
import { SIZE, softmax } from "./preprocess";

export const MODEL_URL = "/model.onnx";

let session: Promise<InferenceSession> | null = null;

/**
 * Load the ONNX model once. The bundler emits the onnxruntime WebAssembly
 * file next to the app's own assets, so no CDN is involved.
 */
export function loadModel(): Promise<InferenceSession> {
  if (!session) {
    session = (async () => {
      const ort = await import("onnxruntime-web/wasm");
      // Multi-threading needs cross-origin isolation headers. The model is
      // small, so one thread is fast enough.
      ort.env.wasm.numThreads = 1;
      return ort.InferenceSession.create(MODEL_URL, { executionProviders: ["wasm"] });
    })();
    session.catch(() => {
      session = null;
    });
  }
  return session;
}

// One inference session must not run twice at the same time, so calls are queued.
let queue: Promise<unknown> = Promise.resolve();

/** Class probabilities for one 28x28 image with values in [0, 1]. */
export function predict(input: Float32Array): Promise<number[]> {
  const result = queue.then(async () => {
    const model = await loadModel();
    const { Tensor } = await import("onnxruntime-web/wasm");
    const feeds = { input: new Tensor("float32", input, [1, 1, SIZE, SIZE]) };
    const { logits } = await model.run(feeds);
    return softmax(logits.data as Float32Array);
  });
  queue = result.catch(() => undefined);
  return result;
}
