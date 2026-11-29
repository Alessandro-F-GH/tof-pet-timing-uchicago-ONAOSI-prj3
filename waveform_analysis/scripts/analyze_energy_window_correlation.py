"""Compare S-LIN energy windows against timing wide on matched blind events."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from .analyze_energy_timing_correlation import read_predictions, tukey, moments, paired_board, variance_contribution, write_csv

def residual_covariances(pred, led, ml, draws, rng):
    """Cross-channel associations on a fixed, already matched core.

    Bootstrap the same event indices for all terms of LED = correction + ML.
    Covariances use the sample convention (ddof=1).
    """
    names = ("onishi", "wide", "wide_minus_onishi")
    targets = ("timing_led", "timing_correction", "timing_ml")
    energy = np.column_stack((pred[:, 0], pred[:, 1], pred[:, 1]-pred[:, 0]))
    timing = np.column_stack((led[:, 2], pred[:, 2], ml[:, 2]))
    values = np.column_stack((energy, timing))

    def measures(v):
        centered = v-v.mean(axis=0)
        cov = centered.T @ centered / (len(v)-1)
        cross = cov[:3, 3:]
        scale = np.sqrt(np.outer(np.diag(cov)[:3], np.diag(cov)[3:]))
        rho = np.divide(cross, scale, out=np.full_like(cross, np.nan), where=scale>0)
        return np.stack((cross, rho))

    point = measures(values)
    boot = np.array([measures(values[rng.integers(len(values), size=len(values))])
                     for _ in range(draws)])

    def finite(v):
        return float(v) if np.isfinite(v) else None

    def ci(a):
        a = a[np.isfinite(a)]
        return np.quantile(a, [.025,.975]).tolist() if len(a)>=max(10,draws//2) else None

    result = {}
    for i, name in enumerate(names):
        entry = {}
        for j, target in enumerate(targets):
            entry[target] = {
                "covariance_ps2": finite(point[0,i,j]),
                "covariance_ps2_ci95": ci(boot[:,0,i,j]),
                "rho": finite(point[1,i,j]),
                "rho_ci95": ci(boot[:,1,i,j]),
            }
        entry["covariance_identity_error_ps2"] = float(
            point[0,i,0]-point[0,i,1]-point[0,i,2])
        result[name] = entry
    return result


def compare_runs(paths, k, draws, rng):
    runs = [read_predictions(p) for p in paths]
    ids = np.intersect1d(np.intersect1d(runs[0][0], runs[1][0]), runs[2][0])
    if len(ids) < 20:
        raise ValueError("Too few common events")
    ix = [np.argsort(r[0])[np.searchsorted(np.sort(r[0]), ids)] for r in runs]
    led, ml, pred = [np.column_stack([r[j][i] for r,i in zip(runs,ix)]) for j in (1,2,3)]
    _, lf = tukey(led,k)
    _, mf = tukey(ml,k)
    names = ("onishi","wide","wide_minus_onishi")
    def pairs(x):
        return [x[:,[0,2]], x[:,[1,2]], np.column_stack((x[:,1]-x[:,0],x[:,2]))]
    def metrics(x):
        return np.array([[m["rho"],m["covariance_ps2"]] for m in map(moments,pairs(x))],float)
    def ci(a):
        a = a[np.isfinite(a)]
        return np.quantile(a,[.025,.975]).tolist() if len(a) >= max(10,draws//2) else None
    summary = {"matched":int(len(ids)), "run_paths":[str(p) for p in paths],
               "energy_led_difference_std_ps":float(np.std(led[:,0]-led[:,1])),
               "cores":{}}
    rows=[]
    for label,mask in (("led_core",~lf.any(axis=1)),("joint_core",~(lf|mf).any(axis=1))):
        x=pred[mask]
        if len(x)<20:
            raise ValueError(f"Too few events in {label}")
        boot=np.array([metrics(x[rng.integers(len(x),size=len(x))]) for _ in range(draws)])
        point=metrics(x)
        comparisons={}
        for j,(name,pair) in enumerate(zip(names,pairs(x))):
            m=moments(pair)
            m.update(rho_ci95=ci(boot[:,j,0]),covariance_ps2_ci95=ci(boot[:,j,1]))
            comparisons[name]=m
            rows.append({"core":label,"comparison":name,**m})
        delta=point[1]-point[0]
        summary["cores"][label]={"n":len(x),"comparisons":comparisons,
            "wide_minus_onishi_difference":{"rho":float(delta[0]),
            "rho_ci95":ci(boot[:,1,0]-boot[:,0,0]),
            "covariance_ps2":float(delta[1]),
            "covariance_ps2_ci95":ci(boot[:,1,1]-boot[:,0,1])}}
    # Use a separate RNG stream so existing bootstrap outputs remain unchanged.
    residual_rng = np.random.default_rng(rng.integers(0, 2**63))
    for label, mask in (("led_core", ~lf.any(axis=1)),
                        ("joint_core", ~(lf|mf).any(axis=1))):
        summary["cores"][label]["cross_channel_residuals"] = residual_covariances(
            pred[mask], led[mask], ml[mask], draws, residual_rng)
    # Fixed LED tails on the original wide-wide matched population.
    data=paired_board(paths[1],paths[2])
    _,flags=tukey(data["led"],k)
    tail=flags.any(axis=1)
    summary["fixed_led_outliers"]={"n":int(tail.sum()),"matched":data["matched"],
        "led_variance_share":variance_contribution(data["led"],tail),
        "ml_variance_share":variance_contribution(data["ml"],tail)}
    for j,ch in enumerate(("energy","timing")):
        summary["fixed_led_outliers"][ch]={key+"_rmse_ps":
            float(np.sqrt(np.mean(data[key][tail,j]**2))) if tail.any() else None
            for key in ("led","ml","prediction")}
    return summary,rows,pred[~lf.any(axis=1)]

def plot(board,x,summary,out):
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),constrained_layout=True)
    stats=summary["cores"]["led_core"]["comparisons"]
    for ax,key,v,label in zip(axes,("onishi","wide","wide_minus_onishi"),
        (x[:,0],x[:,1],x[:,1]-x[:,0]),("Energy Onishi","Energy Wide","Energy Wide - Onishi")):
        ax.hexbin(v,x[:,2],gridsize=55,mincnt=1,bins="log",rasterized=True)
        m=stats[key]
        rho=m["rho"]
        ax.set(xlabel=label+" correction [ps]",ylabel="Timing Wide correction [ps]",
               title=f"{board}: rho={rho:.3f}" if rho is not None else f"{board}: rho undefined")
    for ext in ("pdf","png"):
        fig.savefig(out/f"correction_windows.{ext}",dpi=180)
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for board in ("uc","fbk"):
        for run in ("energy-onishi","energy-wide","timing-wide"):
            p.add_argument(f"--{board}-{run}-run",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--iqr-multiplier",type=float,default=3)
    p.add_argument("--bootstrap",type=int,default=300)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if a.bootstrap<20: p.error("--bootstrap must be >=20")
    rng=np.random.default_rng(a.seed)
    for board in ("UC","FBK"):
        paths=[getattr(a,board.lower()+"_"+key+"_run") for key in
               ("energy_onishi","energy_wide","timing_wide")]
        summary,rows,x=compare_runs(paths,a.iqr_multiplier,a.bootstrap,rng)
        out=a.output_dir/board
        out.mkdir(parents=True,exist_ok=True)
        (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
        write_csv(out/"correction_correlations.csv",rows)
        residual_rows = []
        for core, entry in summary["cores"].items():
            for name, comparisons in entry["cross_channel_residuals"].items():
                for target in ("timing_led", "timing_correction", "timing_ml"):
                    m = comparisons[target]
                    residual_rows.append({
                        "core": core, "n": entry["n"], "energy_correction": name,
                        "timing_quantity": target,
                        "covariance_ps2": m["covariance_ps2"],
                        "covariance_ps2_ci95_low": (m["covariance_ps2_ci95"] or [None,None])[0],
                        "covariance_ps2_ci95_high": (m["covariance_ps2_ci95"] or [None,None])[1],
                        "rho": m["rho"],
                        "rho_ci95_low": (m["rho_ci95"] or [None,None])[0],
                        "rho_ci95_high": (m["rho_ci95"] or [None,None])[1],
                        "covariance_identity_error_ps2": comparisons["covariance_identity_error_ps2"],
                    })
        write_csv(out/"cross_channel_residuals.csv", residual_rows)
        plot(board,x,summary,out)
        print(board,json.dumps(summary,indent=2),flush=True)

if __name__=="__main__":
    main()
