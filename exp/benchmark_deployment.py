"""Serial deployment benchmark; includes single-record preprocessing latency."""
import json
import time
import numpy as np
import pandas as pd
from run_validation import DATASETS, OUT, dataset, preprocess, model, sources, features


def main():
    rows = []
    for name in DATASETS:
        frame, y, cat, _ = dataset(name)
        spec = json.loads((OUT / f"splits_{name}.json").read_text())
        split = spec["splits"][0]
        tr, te = np.array(split["train"]), np.array(split["test"])
        pp = preprocess(frame, cat)
        Xtr, Xte = pp.fit_transform(frame.iloc[tr]), pp.transform(frame.iloc[te])
        for method in ["CART", "BFS0", "BFS2"]:
            fits = []
            for _ in range(10):
                m = model(method, {}, 170, Xtr.shape[1])
                t0 = time.perf_counter(); m.fit(Xtr, y[tr]); fits.append(time.perf_counter() - t0)
            batch, single, tree = [], [], []
            record = frame.iloc[te[:1]]
            for _ in range(10):
                m.predict(pp.transform(record))
            for _ in range(100):
                t0 = time.perf_counter(); m.predict(Xte); batch.append(time.perf_counter() - t0)
                t0 = time.perf_counter(); m.predict(Xte[:1]); tree.append(time.perf_counter() - t0)
                t0 = time.perf_counter(); m.predict(pp.transform(record)); single.append(time.perf_counter() - t0)
            rows.append({"dataset": name, "method": method, "n_train": len(tr), "n_test": len(te), "fit_ms_mean": 1000*np.mean(fits), "fit_ms_std": 1000*np.std(fits, ddof=1), "batch_us_per_row_median": 1e6*np.median(batch)/len(te), "tree_single_us_median": 1e6*np.median(tree), "end_to_end_single_ms_median": 1000*np.median(single), "end_to_end_single_ms_p95": 1000*np.percentile(single, 95), "fit_repeats": 10, "latency_repeats": 100})
        print("deployment", name, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "deployment_runtime.csv", index=False)


if __name__ == "__main__":
    main()
