# MNIST web demo

Draw a digit and a CNN trained on MNIST recognises it in the browser with `onnxruntime-web`. Static Next.js site, no backend.

```bash
npm install
npm run dev         # http://localhost:3000
npm run lint
npm run typecheck
npm test            # preprocessing unit tests (vitest)
npm run build       # static export in out/
```

| Path | Purpose |
| --- | --- |
| `public/model.onnx` | CNN exported with `mnist-export` (99.30 % test accuracy) |
| `lib/preprocess.ts` | MNIST-style preprocessing: crop, fit to 20 x 20, centre by mass in 28 x 28 |
| `lib/model.ts` | Loads the model once and runs inference, one call at a time |
| `components/DigitDemo.tsx` | Drawing canvas, prediction and probability bars |

Live at [mnist-from-scratch.vercel.app](https://mnist-from-scratch.vercel.app). The Vercel project is connected to this repository with `web` as its root directory: pull requests get a preview and `main` is deployed to production. `vercel.json` sets the Next.js preset; without it Vercel serves only `public/`.

See the [main README](../README.md) for training and export.
