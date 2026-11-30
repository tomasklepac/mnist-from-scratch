import DigitDemo from "@/components/DigitDemo";
import styles from "./page.module.css";

const REPO = "https://github.com/tomasklepac/mnist-from-scratch";

export default function Home() {
  return (
    <main className={styles.main}>
      <header className={styles.header}>
        <h1>Handwritten digit recognition</h1>
        <p>
          Draw a digit from 0 to 9. A small convolutional network, trained on MNIST, recognises it
          directly in your browser with <code>onnxruntime-web</code>. Nothing is sent to a server.
        </p>
      </header>

      <DigitDemo />

      <section className={styles.notes}>
        <h2>How it works</h2>
        <ol>
          <li>
            The drawing is cropped, scaled to fit a 20 x 20 box and centred by its centre of mass in
            a 28 x 28 image, the same way the MNIST digits were prepared.
          </li>
          <li>
            The CNN (two convolution blocks, 422k parameters, 1.7 MB) returns ten scores. Softmax
            turns them into probabilities.
          </li>
          <li>
            The model reaches 99.30 % accuracy on the MNIST test set. The same project also contains
            a neural network written from scratch in NumPy (98.23 %).
          </li>
        </ol>
      </section>

      <footer className={styles.footer}>
        Source code, training scripts and results:{" "}
        <a href={REPO}>github.com/tomasklepac/mnist-from-scratch</a>
      </footer>
    </main>
  );
}
