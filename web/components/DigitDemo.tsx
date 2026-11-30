"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { loadModel, predict } from "@/lib/model";
import { SIZE, toMnist } from "@/lib/preprocess";
import styles from "./DigitDemo.module.css";

const CANVAS = 280;
const STROKE = 18;

type Status = "loading" | "ready" | "error";

/** Fill the drawing canvas with black and clear the preview. */
function paintBlank(canvas: HTMLCanvasElement | null, preview: HTMLCanvasElement | null) {
  const ctx = canvas?.getContext("2d", { willReadFrequently: true });
  if (ctx) {
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, CANVAS, CANVAS);
  }
  preview?.getContext("2d")?.clearRect(0, 0, SIZE, SIZE);
}

export default function DigitDemo() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const previewRef = useRef<HTMLCanvasElement>(null);
  const last = useRef<{ x: number; y: number } | null>(null);
  const pending = useRef(false);
  const requestId = useRef(0);

  const [status, setStatus] = useState<Status>("loading");
  const [probs, setProbs] = useState<number[] | null>(null);

  const context = () => canvasRef.current?.getContext("2d", { willReadFrequently: true });

  const clear = () => {
    paintBlank(canvasRef.current, previewRef.current);
    requestId.current++;
    setProbs(null);
  };

  useEffect(() => {
    paintBlank(canvasRef.current, previewRef.current);
    loadModel()
      .then(() => setStatus("ready"))
      .catch((err) => {
        console.error(err);
        setStatus("error");
      });
  }, []);

  const showPreview = (input: Float32Array) => {
    const ctx = previewRef.current?.getContext("2d");
    if (!ctx) return;
    const image = ctx.createImageData(SIZE, SIZE);
    input.forEach((v, i) => {
      const c = Math.round(v * 255);
      image.data.set([c, c, c, 255], i * 4);
    });
    ctx.putImageData(image, 0, 0);
  };

  const run = useCallback(async () => {
    const ctx = context();
    if (!ctx) return;
    const rgba = ctx.getImageData(0, 0, CANVAS, CANVAS).data;
    const gray = new Float32Array(CANVAS * CANVAS);
    for (let i = 0; i < gray.length; i++) gray[i] = rgba[i * 4] / 255;

    const input = toMnist({ data: gray, width: CANVAS, height: CANVAS });
    if (!input) return;
    showPreview(input);

    const id = ++requestId.current;
    try {
      const p = await predict(input);
      if (id === requestId.current) setProbs(p);
    } catch (err) {
      console.error(err);
      setStatus("error");
    }
  }, []);

  // Predict at most once per animation frame while drawing.
  const schedule = useCallback(() => {
    if (pending.current) return;
    pending.current = true;
    requestAnimationFrame(() => {
      pending.current = false;
      void run();
    });
  }, [run]);

  const point = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * CANVAS,
      y: ((e.clientY - rect.top) / rect.height) * CANVAS,
    };
  };

  const draw = (from: { x: number; y: number }, to: { x: number; y: number }) => {
    const ctx = context();
    if (!ctx) return;
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = STROKE;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();
  };

  const onPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    const p = point(e);
    last.current = p;
    draw(p, p);
    schedule();
  };

  const onPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!last.current) return;
    const p = point(e);
    draw(last.current, p);
    last.current = p;
    schedule();
  };

  const onPointerUp = () => {
    last.current = null;
    schedule();
  };

  const best = probs ? probs.indexOf(Math.max(...probs)) : null;

  return (
    <div className={styles.demo}>
      <div className={styles.left}>
        <canvas
          ref={canvasRef}
          className={styles.canvas}
          width={CANVAS}
          height={CANVAS}
          aria-label="Drawing area. Draw one digit from 0 to 9."
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerCancel={onPointerUp}
        />
        <div className={styles.toolbar}>
          <button type="button" className={styles.button} onClick={clear}>
            Clear
          </button>
          <span className={styles.status}>
            {status === "loading" && "Loading model..."}
            {status === "ready" && (probs ? "Draw again or clear" : "Draw a digit from 0 to 9")}
            {status === "error" && "The model could not be loaded."}
          </span>
        </div>
      </div>

      <div className={styles.right}>
        <div className={styles.result}>
          <div>
            <div className={styles.label}>Prediction</div>
            <div className={styles.digit}>{best ?? "-"}</div>
            <div className={styles.confidence}>
              {probs && best !== null ? `${(100 * probs[best]).toFixed(1)} % confidence` : " "}
            </div>
          </div>
          <div>
            <div className={styles.label}>Model input (28 x 28)</div>
            <canvas ref={previewRef} className={styles.preview} width={SIZE} height={SIZE} />
          </div>
        </div>

        <ol className={styles.bars} aria-label="Probability for each digit">
          {Array.from({ length: 10 }, (_, d) => {
            const p = probs?.[d] ?? 0;
            return (
              <li key={d} className={d === best ? styles.best : undefined}>
                <span className={styles.barDigit}>{d}</span>
                <span className={styles.track}>
                  <span className={styles.fill} style={{ width: `${(100 * p).toFixed(2)}%` }} />
                </span>
                <span className={styles.value}>{(100 * p).toFixed(1)} %</span>
              </li>
            );
          })}
        </ol>
      </div>
    </div>
  );
}
