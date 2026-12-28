import { useState } from "react";
import { api, type Context, fmt } from "./api";
export default function Experience({ run }: Context) {
  const samples = run.extra.examples,
    init = samples[0]?.pixels.flat() ?? Array(64).fill(0);
  const [pixels, set] = useState<number[]>(init),
    [erase, toggle] = useState(false),
    [result, predict] = useState<any>(),
    [busy, load] = useState(false),
    [error, fail] = useState("");
  function edit(x: number[]) {
    set(x);
    predict(null);
    fail("");
  }
  function point(i: number) {
    if (i >= 0 && i < 64 && !busy) {
      const a = [...pixels];
      a[i] = erase ? 0 : 1;
      edit(a);
    }
  }
  async function send() {
    load(true);
    try {
      predict(
        await api("predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ pixels, model: run.params.model }),
        }),
      );
      fail("");
    } catch (e) {
      fail((e as Error).message);
    } finally {
      load(false);
    }
  }
  return (
    <section className="panel feature">
      <div className="sectionhead">
        <div>
          <div className="eyebrow">8 × 8 input</div>
          <h2>Draw a digit</h2>
        </div>
        <div className="seg">
          {["Pen", "Erase"].map((x, i) => (
            <button
              key={x}
              aria-pressed={erase === !!i}
              onClick={() => toggle(!!i)}
            >
              {x}
            </button>
          ))}
          <button disabled={busy} onClick={() => edit(Array(64).fill(0))}>
            Clear
          </button>
        </div>
      </div>
      <div className="inkarea">
        <div>
          <div
            className="drawing"
            onPointerMove={(evt) => {
              if (!evt.buttons) return;
              const r = evt.currentTarget.getBoundingClientRect();
              const x = Math.floor(((evt.clientX - r.left) * 8) / r.width),
                y = Math.floor(((evt.clientY - r.top) * 8) / r.height);
              if (x >= 0 && x < 8) point(8 * y + x);
            }}
          >
            {pixels.map((v, i) => (
              <button
                className="cell"
                key={i}
                aria-label={"Pixel " + (i + 1)}
                aria-pressed={v > 0}
                onPointerDown={(e) => {
                  e.currentTarget.releasePointerCapture?.(e.pointerId);
                  point(i);
                }}
                onClick={(e) => {
                  if (e.detail === 0) point(i);
                }}
                style={{ background: "rgba(255,255,255," + v + ")" }}
              />
            ))}
          </div>
          <button
            className="primary"
            style={{ width: "100%", marginTop: 10 }}
            onClick={send}
            disabled={busy || !pixels.some(Boolean)}
          >
            {busy ? "Scoring…" : "Predict digit"}
          </button>
        </div>
        <div>
          <h3>Held-out samples</h3>
          <div className="toolsline">
            {samples.slice(0, 10).map((s: any, i: number) => (
              <button
                disabled={busy}
                key={i}
                className="chip"
                onClick={() => edit(s.pixels.flat())}
              >
                {s.actual_digit}
              </button>
            ))}
          </div>
          {error && <p role="alert">{error}</p>}
          {result ? (
            <>
              <div className="inspect">
                <div>
                  <small>Prediction</small>
                  <b data-testid="digit">{result.digit}</b>
                </div>
                <div>
                  <small>Top score</small>
                  <b>{fmt(100 * result.probabilities[result.digit], 2)}%</b>
                </div>
              </div>
              <div className="prob">
                {result.probabilities.map((v: number, i: number) => (
                  <div key={i} title={fmt(v * 100) + "%"}>
                    <i style={{ height: Math.max(1, 68 * v) }} />
                    {i}
                  </div>
                ))}
              </div>
              {result.activations.length > 0 && (
                <>
                  <small className="hint">
                    Hidden layer · brighter units are more active
                  </small>
                  <div className="neurons">
                    {result.activations.map((v: number, i: number) => (
                      <i
                        title={"Unit " + (i + 1) + " · " + fmt(v)}
                        key={i}
                        style={{
                          opacity:
                            0.08 +
                            (0.92 * v) / (Math.max(...result.activations) || 1),
                        }}
                      />
                    ))}
                  </div>
                </>
              )}
            </>
          ) : (
            <p className="hint">
              Choose a test image or sketch a centered digit. Run the selected
              model to see all ten class scores. The drawing is separate from
              the benchmark.
            </p>
          )}
        </div>
      </div>
    </section>
  );
}
