"""Exploratory shared Ridge: concatenate filtered wide energy and timing inputs.

Reuse the saved benchmark configurations, prepared datasets, control masks,
alpha grid, development CV and CTR metric. No changes to the main pipeline.
Both estimators predict the TIMING LED residual on identical matched events.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from waveform_analysis.core.io import atomic_json, canonical_hash
from waveform_analysis.data.prepared_cache import PreparedCacheLookup
from waveform_analysis.data.results import resolve_run_config, read_run_manifest
from waveform_analysis.data.splits import make_cv_split
from waveform_analysis.data.view import model_sample_mask, model_target
from waveform_analysis.engine.linear_window_scan import _choose_alpha
from waveform_analysis.models.linear import shared_linear_ridge as ridge
from waveform_analysis.reporting.stats import metric_values, paired_model_bootstrap
from waveform_analysis.scripts.analyze_energy_timing_correlation import read_predictions

MODES = ("energy_to_energy", "timing_to_timing")


def join(energy, timing):
    e, t = np.asarray(energy.event_index), np.asarray(timing.event_index)
    if len(np.unique(e)) != len(e) or len(np.unique(t)) != len(t):
        raise ValueError("Duplicate event IDs")
    ids, ei, ti = np.intersect1d(e, t, assume_unique=True, return_indices=True)
    if len(ids) < 20:
        raise ValueError("Too few matched events")
    return ids, ei, ti


def features(energy, timing, ei, ti, masks, chunk=512):
    """Equivalent to detector-wise concatenation followed by s1-s2.

    Allocate only the difference matrix, not a full concatenated pair tensor.
    Preserve the original channel-specific normalization and timing mask.
    """
    ne, nt = (int(m.sum()) for m in masks)
    x = np.empty((len(ei), ne+nt), dtype=np.float64)
    for begin in range(0, len(ei), chunk):
        end = min(begin+chunk, len(ei))
        for data, indices, mask, family, offset in (
            (energy, ei, masks[0], "energy", 0),
            (timing, ti, masks[1], "timing", ne),
        ):
            waves = getattr(data, family+"_windows")
            pair = np.asarray(waves[indices[begin:end]], dtype=np.float32)[:, :, mask]
            _, diff = ridge.fit_transform({}, pair, seed=0, config={})
            x[begin:end, offset:offset+diff.shape[1]] = diff
    return x


def run(args):
    paths = (args.energy_run, args.timing_run)
    cfg = [resolve_run_config(p) for p in paths]
    manifests = [read_run_manifest(p) for p in paths]
    for c, mode in zip(cfg, MODES):
        lp = c["preprocessing"].get("lowpass", {})
        if (c["mode"] != mode or c["model"]["name"] != "shared_linear_ridge"
                or c["window_name"] != "wide" or not lp.get("enabled")
                or float(lp.get("cutoff_GHz", 0)) != 2 or int(lp.get("order", 0)) != 5):
            raise ValueError("Expected filtered 2 GHz/order 5 wide shared Ridge runs")
        if args.cache_root is not None:
            c["preprocessing"]["cache_dir"] = str(args.cache_root.resolve()/"preprocessing")
    for role in ("control", "development", "blind"):
        if cfg[0][role] != cfg[1][role]:
            raise ValueError(f"Different {role} acquisition or detector mapping")
    if cfg[0]["window_ns"] != cfg[1]["window_ns"]:
        raise ValueError("Energy and timing wide windows differ")
    tc = cfg[1]
    seed = int(tc["seed"])
    limit = float(tc["ml_output"]["max_abs_ps"])
    cv = tc["cross_validation"]
    fit_cfg = tc["fit"]
    alphas = [p["ridge_alpha"] for p in ridge.candidates(tc["model"]["space"])]
    lookup = PreparedCacheLookup()
    dev = [lookup.find("development", c, m) for c,m in zip(cfg,manifests)]
    masks = [model_sample_mask(d, mode) for d,mode in zip(dev,MODES)]
    times = [np.asarray(getattr(d, f+"_time_ps")) for d,f in zip(dev,("energy","timing"))]
    ids, ei, ti = join(*dev)
    y = model_target(dev[1], MODES[1])[ti]
    ne, nt = (int(m.sum()) for m in masks)
    split = make_cv_split(len(ids), population_identity=canonical_hash({
        "energy":dev[0].manifest["analysis_protocol_identity"],
        "timing":dev[1].manifest["analysis_protocol_identity"],
        "event_ids":ids.tolist()}), batch_seed=seed, n_folds=int(cv["folds"]),
        shuffle=bool(cv["shuffle"]))
    if any(len(f.validation)<int(cv["minimum_events_per_fold"]) for f in split.folds):
        raise ValueError("Too few development events per fold")
    print(f"DEVELOPMENT | n={len(ids)} | energy={ne} timing={nt} | alphas={len(alphas)}",flush=True)
    x = features(*dev, ei, ti, masks, args.chunk_size)
    models, summary = {}, {}
    for name, start in (("timing_only",ne),("energy_timing",0)):
        v = x[:,start:]
        print(f"CV START | {name} | features={v.shape[1]}",flush=True)
        alpha, score = _choose_alpha(v,y,split,alphas,cv,fit_cfg,seed,limit)
        models[name] = ridge.fit({"ridge_alpha":alpha},v,y,seed=seed,config=tc)
        summary[name] = {"alpha":alpha,"cv_score_ps":score,"features":v.shape[1]}
        print(f"CV DONE | {name} | alpha={alpha:g} | {cv['metric']}={score:.3f} ps",flush=True)
        del v
    del x, dev
    # Open independent test cache only after selection and final fit.
    test = [lookup.find("blind",c,m) for c,m in zip(cfg,manifests)]
    for d, mode, family, mask, time in zip(test,MODES,("energy","timing"),masks,times):
        if not np.array_equal(mask,model_sample_mask(d,mode)) or not np.array_equal(time,getattr(d,family+"_time_ps")):
            raise ValueError("Development/test sample grid or mask mismatch")
    bid, bei, bti = join(*test)
    target = np.asarray(model_target(test[1],MODES[1])[bti],np.float64)
    # Check against the original timing benchmark and evaluate it on this cohort.
    saved_ids, saved_led, saved_ml, saved_pred = read_predictions(paths[1])
    common, a, b = np.intersect1d(bid,saved_ids,return_indices=True)
    if not np.array_equal(common,bid) or not np.allclose(target,saved_led[b],atol=1e-6,rtol=0):
        raise ValueError("Matched test timing targets disagree with saved benchmark")
    xt = features(*test,bei,bti,masks,args.chunk_size)
    corrections = {"saved_timing":saved_pred[b]}
    for name,start in (("timing_only",ne),("energy_timing",0)):
        corrections[name] = np.clip(ridge.predict(models[name],xt[:,start:]),-limit,limit)
    del xt
    residuals = {name:target-p for name,p in corrections.items()}
    summary["led"] = metric_values(target,fit_cfg,seed=seed)
    summary["saved_timing"] = {}
    for name,r in residuals.items():
        summary[name].update(metric_values(r,fit_cfg,seed=seed))
    bootstrap = args.bootstrap if args.bootstrap is not None else int(tc["bootstrap"]["n_resamples"])
    differences = {name:{metric:paired_model_bootstrap(
        bid,residuals[name],bid,residuals["energy_timing"],fit_cfg,
        metric=metric,n_resamples=bootstrap,seed=seed)
        for metric in ("ctr","rmse")} for name in ("timing_only","saved_timing")}
    out = args.output_dir.resolve()
    out.mkdir(parents=True,exist_ok=True)
    atomic_json(out/"summary.json",{
        "exploratory_warning":"Previously inspected test set; not a new untouched holdout.",
        "run_paths":[str(p.resolve()) for p in paths],"target":"timing LED residual",
        "window_ns":tc["window_ns"],"energy_samples":ne,"timing_samples":nt,
        "n_development":len(ids),"n_test":len(bid),"cv":cv,"alpha_grid":alphas,
        "results":summary,"paired_baseline_minus_joint":differences})
    np.savez_compressed(out/"predictions.npz",event_id=bid,led_residual_ps=target,
        prediction_ps=corrections["energy_timing"],corrected_ps=residuals["energy_timing"],
        timing_only_prediction_ps=corrections["timing_only"],
        timing_only_corrected_ps=residuals["timing_only"],
        saved_timing_corrected_ps=residuals["saved_timing"])
    for name, item in summary.items():
        print(f"TEST | {name} | CTR={item['ctr_ps']:.3f} ps | RMSE={item['rmse_ps']:.3f} ps",flush=True)
    print(f"OUTPUT | {out}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--energy-run",type=Path,required=True)
    p.add_argument("--timing-run",type=Path,required=True)
    p.add_argument("--cache-root",type=Path,help="Optional cache parent, as in linear window scans")
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--chunk-size",type=int,default=512)
    p.add_argument("--bootstrap",type=int)
    args=p.parse_args()
    if args.chunk_size<1 or (args.bootstrap is not None and args.bootstrap<1):
        p.error("Chunk size and bootstrap must be positive")
    run(args)


if __name__=="__main__":
    main()
