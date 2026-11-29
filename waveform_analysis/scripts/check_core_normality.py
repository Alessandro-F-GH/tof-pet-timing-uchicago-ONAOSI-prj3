"""Residual distributions, fixed LED core, Gaussian diagnostics and shared outliers.

No training. Waveform example is optional and reads only existing prepared caches.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from waveform_analysis.scripts.analyze_energy_timing_correlation import (
    paired_board, tukey, write_csv, variance_contribution,
)
from waveform_analysis.data.results import resolve_run_config, read_run_manifest
from waveform_analysis.reporting.stats import metric_values


def rmse(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64)**2))) if len(x) else None


def describe(x, fit_cfg, seed):
    sigma = float(np.std(x, ddof=1))
    ad = stats.anderson(x, dist="norm")
    ctr = metric_values(x, fit_cfg, seed=seed)["ctr_ps"]
    return dict(n=len(x), mean_ps=float(np.mean(x)), sigma_ps=sigma,
                ctr_ps=float(ctr), rmse_ps=rmse(x),
                gaussian_fwhm_ps=2.354820045*sigma,
                ctr_over_gaussian_fwhm=float(ctr/(2.354820045*sigma)),
                anderson_darling=float(ad.statistic),
                ad_reference_critical_5pct=float(ad.critical_values[
                    np.argmin(np.abs(ad.significance_level-5))]))


def save(fig, out, name):
    fig.savefig(out/(name+".pdf"), dpi=200)
    fig.savefig(out/(name+".png"), dpi=200)
    plt.close(fig)


def background_estimate(data, fences, flags, gate_ps, offsets):
    """Uniform common-delay approximation: count only shared LED outliers.

    Residuals are centered by channel-specific LED calibration. Under the
    diagonal approximation a common uncentered delay u gives r_j=u-offset_j.
    The accepted u interval is [-gate,gate], assuming the gate is on raw LED
    difference. Use shifted fences to compute the common tail length.
    """
    lo = np.asarray(fences["low_ps"]) + offsets
    hi = np.asarray(fences["high_ps"]) + offsets
    # BOTH outside their own fences: complement of the union of intervals.
    edges = sorted(set([-gate_ps, gate_ps] + [
        float(np.clip(v,-gate_ps,gate_ps)) for v in np.r_[lo,hi]]))
    width = 0.
    core_width = 0.
    for a,b in zip(edges,edges[1:]):
        mid=(a+b)/2
        inside=(mid>=lo)&(mid<=hi)
        if not inside.any():
            width+=b-a
        if inside.all():
            core_width+=b-a
    if width<=0:
        raise ValueError("Shared tail has zero available width")
    shared = flags.all(axis=1)
    n_shared=int(shared.sum())
    density=n_shared/width
    return dict(gate_half_width_ps=gate_ps, shared_tail_width_ps=width,
                joint_core_width_ps=core_width, shared_count=n_shared,
                assumed_offsets_ps=list(map(float,offsets)),
                estimated_random_total=density*2*gate_ps,
                estimated_random_fraction=density*2*gate_ps/data["matched"],
                estimated_random_in_core=density*core_width,
                estimated_random_core_fraction=density*core_width/int((~flags.any(axis=1)).sum()))


def waveform_example(board, paths, data, flags, args, out):
    from waveform_analysis.data.prepared_cache import PreparedCacheLookup
    from waveform_analysis.data.view import model_sample_mask, model_target
    lookup=PreparedCacheLookup()
    shared=np.flatnonzero(flags.all(axis=1))
    if not len(shared):
        print(f"{board}: no shared outlier for waveform example",flush=True)
        return
    # Pick objectively the largest minimum absolute LED residual across channels.
    event_row=shared[np.argmax(np.min(np.abs(data["led"][shared]),axis=1))]
    event_id=int(data["event_id"][event_row])
    core_ids=data["event_id"][~flags.any(axis=1)]
    fig,axes=plt.subplots(2,2,figsize=(11,6),constrained_layout=True)
    for j,(family,path) in enumerate(zip(("energy","timing"),paths)):
        cfg=resolve_run_config(path)
        if args.cache_root is not None:
            cfg["preprocessing"]["cache_dir"]=str(args.cache_root.resolve()/"preprocessing")
        ds=lookup.find("blind",cfg,read_run_manifest(path))
        ids=np.asarray(ds.event_index)
        if len(np.unique(ids))!=len(ids):
            raise ValueError("Duplicate cached event IDs")
        order=np.argsort(ids)
        requested=np.r_[core_ids,event_id]
        pos=np.searchsorted(ids[order],requested)
        if np.any(pos>=len(ids)) or not np.array_equal(ids[order[pos]],requested):
            raise ValueError("Prepared cache does not contain all paired events")
        ix=order[pos]
        expected=np.r_[data["led"][~flags.any(axis=1),j],data["led"][event_row,j]]
        if not np.allclose(model_target(ds,cfg["mode"])[ix],expected,atol=1e-6,rtol=0):
            raise ValueError("Cached targets disagree with saved predictions")
        time=np.asarray(getattr(ds,family+"_time_ps"))/1000
        mask=model_sample_mask(ds,cfg["mode"])
        waves=getattr(ds,family+"_windows")
        transform=getattr(ds,family+"_transform")
        # Use full preprocessed waveform for display, including clipped samples;
        # indicate which timing samples were excluded from the actual model.
        total=np.zeros((2,len(time)),float)
        square=np.zeros_like(total)
        for start in range(0,len(core_ids),256):
            x=np.asarray(transform.inverse(waves[ix[start:min(start+256,len(core_ids))]]),float)
            total+=x.sum(axis=0)
            square+=np.square(x).sum(axis=0)
        mean=total/len(core_ids)
        sd=np.sqrt(np.maximum(0,(square-len(core_ids)*mean**2)/(len(core_ids)-1)))
        example=np.asarray(transform.inverse(waves[ix[-1]]),float)
        for d,ax in enumerate(axes[j]):
            ax.fill_between(time,mean[d]-sd[d],mean[d]+sd[d],color="tab:blue",alpha=.22,label="Core mean ± SD")
            ax.plot(time,mean[d],color="tab:blue",lw=1,label="Core mean")
            ax.plot(time,example[d],color="tab:red",lw=.9,label="Shared outlier")
            if not mask.all():
                ax.fill_between(time,0,1,where=~mask,transform=ax.get_xaxis_transform(),
                                color="0.5",alpha=.1,label="Excluded samples")
            ax.set(title=f"{family.capitalize()} — detector {d+1}",
                   xlabel="Time relative to LED [ns]",ylabel="Amplitude [mV]")
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
    fig.suptitle(f"{board} — event {event_id} | LED E={data['led'][event_row,0]:.1f} ps, T={data['led'][event_row,1]:.1f} ps")
    save(fig,out,f"{board.lower()}_shared_outlier_waveforms")
    (out/f"{board.lower()}_shared_outlier.json").write_text(json.dumps({
        "event_id":event_id,"led_ps":data["led"][event_row].tolist(),
        "ml_ps":data["ml"][event_row].tolist(),"core_events":len(core_ids),
        "selection":"largest minimum absolute LED residual among shared outliers"
    },indent=2),encoding="utf-8")


def run(args):
    out=args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    scatter, sax=plt.subplots(2,2,figsize=(9,9),sharex=True,sharey=True)
    scatter.subplots_adjust(left=.15,right=.97,bottom=.10,top=.98,wspace=.05,hspace=.05)
    hist,hax=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    rows,rmse_rows,outlier_rows=[],[],[]
    boards=[]
    for board in ("UC","FBK"):
        paths=[getattr(args,board.lower()+"_"+c+"_run") for c in ("energy","timing")]
        data=paired_board(*paths)
        fences,_=tukey(data["led"],args.iqr_multiplier)
        # Derive a single absolute interval from LED energy quartiles;
        # classify each channel separately, without a diagonal constraint.
        for field in ("q1_ps","q3_ps","iqr_ps","low_ps","high_ps"):
            fences[field]=[fences[field][0]]*2
        lo,hi=fences["low_ps"][0],fences["high_ps"][0]
        flags=(data["led"]<lo)|(data["led"]>hi)
        boards.append((board,paths,data,fences,flags))
    # Common physical axis limits across boards and LED/ML.
    limit=args.gate_ps
    for board,_,data,_,_ in boards:
        for key in ("led","ml"):
            outside=np.any(np.abs(data[key])>limit,axis=1).sum()
            if outside:
                print(f"{board} {key}: {outside} events outside plotted ±{limit:g} ps; retained in statistics",flush=True)
    for i,(board,paths,data,fences,flags) in enumerate(boards):
        union=flags.any(axis=1)
        shared=flags.all(axis=1)
        core=~union
        if core.sum()<20:
            raise ValueError("Too few core events")
        variance={key:variance_contribution(data[key],union) for key in ("led","ml")}
        # Centered residual gate approximation. If raw offsets are known, pass
        # them explicitly; they are not inferred from the blind sample mean.
        offsets=np.asarray(getattr(args,board.lower()+"_offsets_ps"),float)
        estimate=background_estimate(data,fences,flags,args.gate_ps,offsets)
        row=dict(board=board,matched=data["matched"],core=int(core.sum()),
                 fence_reference="energy_led",iqr_multiplier=args.iqr_multiplier,
                 energy_only=int((flags[:,0]&~flags[:,1]).sum()),
                 timing_only=int((flags[:,1]&~flags[:,0]).sum()),
                 shared=int(shared.sum()),union=int(union.sum()),
                 union_fraction=float(union.mean()),shared_fraction=float(shared.mean()),
                 energy_low_ps=fences["low_ps"][0],energy_high_ps=fences["high_ps"][0],
                 timing_low_ps=fences["low_ps"][1],timing_high_ps=fences["high_ps"][1],
                 **estimate)
        for key in ("led","ml"):
            for label,mask in (("union",union),("shared",shared),("core",core),
                               ("energy_selected",flags[:,0]),("timing_selected",flags[:,1])):
                x=data[key][mask]
                row[f"{key}_{label}_rho"]=float(np.corrcoef(x.T)[0,1]) if len(x)>2 else None
        row["shared_given_energy"]=float(shared.sum()/flags[:,0].sum()) if flags[:,0].any() else None
        row["shared_given_timing"]=float(shared.sum()/flags[:,1].sum()) if flags[:,1].any() else None
        outlier_rows.append(row)
        print(f"{board} | matched={data['matched']} | shared={shared.sum()} | union={union.sum()} | "
              f"estimated random fraction={estimate['estimated_random_fraction']:.6f}",flush=True)
        for k,key in enumerate(("led","ml")):
            ax=sax[i,k]
            # Bin the core in a tight common region, but retain all outliers in view.
            xy=data[key][core]
            cl=max(float(np.max(np.abs(d[q][~fl.any(axis=1)]))) for _,_,d,_,fl in boards for q in ("led","ml"))
            ax.hexbin(xy[:,0],xy[:,1],gridsize=70,extent=(-cl,cl,-cl,cl),
                      mincnt=1,cmap="viridis",norm=LogNorm(),rasterized=True)
            for mask,label,color,marker in ((shared,"Shared outliers","tab:red","o"),
                    (flags[:,0]&~flags[:,1],"Energy-only outliers","tab:orange","^"),
                    (flags[:,1]&~flags[:,0],"Timing-only outliers","tab:orange","x")):
                ax.scatter(data[key][mask,0],data[key][mask,1],s=12,c=color,marker=marker,label=label,alpha=.8)
            ax.set(xlim=(-limit,limit),ylim=(-limit,limit),aspect="equal",
                   xlabel="",ylabel="")
            ax.text(.035,.965,f"{board} — {'LED' if key=='led' else 'ML Wide'}",
                    transform=ax.transAxes,ha="left",va="top",fontsize=14)
            ax.grid(alpha=.15)
            ticks=np.arange(-limit,limit+1,500)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            from matplotlib.ticker import FuncFormatter
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1000:g}"))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1000:g}"))
            ax.tick_params(axis="both",labelsize=12)
            ax.label_outer()
        for j,(channel,path) in enumerate(zip(("energy","timing"),paths)):
            cfg=resolve_run_config(path)["fit"]
            rr=dict(board=board,channel=channel,n_full=data["matched"],n_core=int(core.sum()))
            ax=hax[i,j]
            # Fixed physical histogram edges within each channel/board.
            values=np.r_[data["led"][core,j],data["ml"][core,j]]
            bin_width=10.0 if channel=="energy" else 5.0
            lo=np.floor(values.min()/bin_width)*bin_width
            hi=np.ceil(values.max()/bin_width)*bin_width
            edges=np.arange(lo,hi+0.5*bin_width,bin_width)
            for key,label,color in (("led","LED","tab:blue"),("ml","ML Wide","tab:orange")):
                x=data[key][core,j]
                d=describe(x,cfg,args.seed)
                rows.append(dict(board=board,channel=channel,method=label,
                    matched=data["matched"],excluded=int(union.sum()),**d))
                rr.update({f"{key}_full_rmse_ps":rmse(data[key][:,j]),
                           f"{key}_core_rmse_ps":d["rmse_ps"],
                           f"{key}_union_rmse_ps":rmse(data[key][union,j]),
                           f"{key}_shared_rmse_ps":rmse(data[key][shared,j])})
                # Compute directly to avoid reliance on output key names.
                centered=data[key][:,j]-data[key][:,j].mean()
                rr[f"{key}_outlier_variance_share"]=float(np.sum(centered[union]**2)/np.sum(centered**2))
                ax.hist(x,bins=edges,density=False,histtype="step",color=color,label=label)
                print(f"{board} {channel} {label} | core RMSE={d['rmse_ps']:.3f} | "
                      f"CTR={d['ctr_ps']:.3f} | AD={d['anderson_darling']:.3f} | "
                      f"CTR/(2.355 sigma)={d['ctr_over_gaussian_fwhm']:.4f}",flush=True)
            rr["full_rmse_relative_reduction"]=1-rr["ml_full_rmse_ps"]/rr["led_full_rmse_ps"]
            rr["core_rmse_relative_reduction"]=1-rr["ml_core_rmse_ps"]/rr["led_core_rmse_ps"]
            rmse_rows.append(rr)
            ax.set(title=f"{board} {channel}",xlabel="Residual [ps]",ylabel=f"Events / {bin_width:g} ps")
            ax.legend();ax.grid(alpha=.2)
    write_csv(out/"core_normality.csv",rows)
    write_csv(out/"rmse_comparison.csv",rmse_rows)
    write_csv(out/"outlier_statistics.csv",outlier_rows)
    scatter.supxlabel("Energy residual [ns]",y=.047,fontsize=14)
    scatter.supylabel("Timing residual [ns]",x=.018,fontsize=11)
    handles,labels=sax[0,0].get_legend_handles_labels()
    scatter.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.005),ncol=3,frameon=False,fontsize=11)
    save(scatter,out,"residual_scatter")
    save(hist,out,"core_distributions")
    print("AD critical values are nominal: the LED-based core selection is not part of the standard normality null calibration.",flush=True)
    if args.waveforms:
        for board,paths,data,_,flags in boards:
            waveform_example(board,paths,data,flags,args,out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for board in ("uc","fbk"):
        for channel in ("energy","timing"):
            p.add_argument(f"--{board}-{channel}-run",type=Path,required=True)
        p.add_argument(f"--{board}-offsets-ps",type=float,nargs=2,default=(0.,0.),
                       metavar=("ENERGY","TIMING"),help="Raw LED calibration offsets for uniform-background approximation")
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--iqr-multiplier",type=float,default=3,help="Common interval from LED energy quartiles")
    p.add_argument("--gate-ps",type=float,default=2000)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--waveforms",action="store_true",help="Also plot a shared outlier and the core waveform envelope")
    p.add_argument("--cache-root",type=Path,help="Optional portable cache parent (for --waveforms)")
    args=p.parse_args()
    if args.gate_ps<=0: p.error("--gate-ps must be positive")
    run(args)


if __name__=="__main__":
    main()
