"""Generate presentation tables directly from the scored run."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/evaluation"


def table(df):
    return "\n".join(["| "+" | ".join(df.columns)+" |","|"+"---|"*len(df.columns)]+
                     ["| "+" | ".join(str(x) for x in row)+" |" for row in df.itertuples(index=False,name=None)])


def fmt(frame):
    df=frame.copy()
    for col in df.select_dtypes("float"):
        df[col]=df[col].map(lambda x:f"{x:.5f}" if pd.notna(x) else "—")
    return table(df)


def main():
    import hashlib
    receipt=json.loads((OUT/"evaluation_receipt.json").read_text())
    verified=json.loads((OUT/"verification.json").read_text())
    if (verified.get("status")!="passed" or verified["evaluation_sha256"]!=hashlib.sha256(
        (OUT/"evaluation_receipt.json").read_bytes()).hexdigest()):
        raise ValueError("Verification required for this run")
    for name,h in receipt["outputs"].items():
        if hashlib.sha256((OUT/(name+".csv")).read_bytes()).hexdigest()!=h:
            raise ValueError("Changed benchmark table: "+name)
    benchmark=pd.read_csv(OUT/"benchmark.csv")
    gains=pd.read_csv(OUT/"paired_gains.csv")
    sens=pd.read_csv(OUT/"sensitivity_excluding_exposed.csv")
    groups=pd.read_csv(OUT/"error_groups.csv")
    cat_diff=pd.read_csv(OUT/"category_contrasts.csv")
    examples=pd.read_csv(OUT/"error_examples.csv")
    clipped=benchmark.query("prediction=='clipped'")
    macro=clipped.query("scope=='macro'")[["family","arm","mae"]].rename(columns={"mae":"macro_mae"})
    tab=macro.merge(clipped.query("scope=='micro'")[["family","arm","mae","rmse","r2"]],on=["family","arm"]).rename(columns={"mae":"micro_mae"})
    primary=gains.query("without=='B2'")
    main_effect=primary.query("scope=='macro'").iloc[0]
    reduced=sens.query("without=='B2' and scope=='macro'").iloc[0]
    verdict=("بازه کاملاً بالای صفر است." if main_effect.lower95>0 else
             "بازه کاملاً زیر صفر است." if main_effect.upper95<0 else "بازه صفر را هم در بر می‌گیرد.")
    history=[]
    for path in sorted((ROOT/"results/training/checkpoints").glob("*/*/*/trial_*.json")):
        record=json.loads(path.read_text())
        selected=json.loads((path.parent/"selected.json").read_text())
        history.append(dict(category=path.parents[2].name,family=path.parents[1].name,arm=path.parent.name,
            trial=record["trial"],selected=record["trial"]==selected["trial"],seed=record["seed"],
            best_stage=record["best_stage"],total_stages=len(record["history"]),mae_validation=record["validation_mae"],
            raw_train_mae_at_best=record["history"][record["best_stage"]-1]["train_raw_mae"],
            seconds=record["seconds"],params=json.dumps(record["params"],sort_keys=True)))
    history=pd.DataFrame(history)
    if len(history)!=352 or history.selected.sum()!=44: raise ValueError("Incomplete tuning")
    history.to_csv(OUT/"validation_trials.csv",index=False)
    history[history.selected].to_csv(OUT/"selected_models.csv",index=False)
    ceilings={"linear":100,"hgb":1000,"mlp":200}
    timing=history.assign(at_cap=history.apply(lambda row:row.total_stages==ceilings[row.family],axis=1)).groupby("family").agg(
        trials=("trial","size"),median_seconds=("seconds","median"),max_seconds=("seconds","max"),trials_at_cap=("at_cap","sum")).reset_index()
    diff=cat_diff.query("without=='B2'").copy()
    stable=diff.query("simultaneous_lower95>0 or simultaneous_upper95<0")
    top=groups.query("without=='B2' and n>=30").sort_values("mae_with",ascending=False).groupby("category",sort=False).head(1)
    extremes=examples.query("without=='B2' and category=='Electronics'").groupby("ranking",sort=False).head(1)
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig=Figure(figsize=(8,3.8),layout="constrained")
    FigureCanvasAgg(fig)
    ax=fig.subplots()
    graph=primary.reset_index(drop=True)
    colors=["#315f82"]*4+["#933f21"]*2
    for i,r in graph.iterrows():
        ax.plot([100*r.lower95,100*r.upper95],[i,i],color=colors[i],linewidth=2)
        ax.scatter(100*r.gain_mae,i,color=colors[i],s=32)
    ax.axvline(0,color="0.5",linestyle="--",linewidth=1)
    ax.set_yticks(range(len(graph)),graph.scope.str.replace("_"," "))
    ax.invert_yaxis()
    ax.set_xlabel("Reduction in MAE (percentage points); positive favors adding text")
    ax.set_title("First five reviews: paired effect of adding text to ratings",loc="left")
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT/"primary_gain.png",dpi=160)
    macro_scores=macro.set_index(["family","arm"]).macro_mae
    extended=gains.query("without=='S' and scope=='macro'").set_index("family")
    interpretation=(f"Macro MAE برای B1 برابر {macro_scores['baseline','B1']:.5f} و برای B2+T برابر {macro_scores['linear','B2+T']:.5f} بود. "
        "کاهش خطا در مقایسهٔ S با ST به‌ترتیب برای خطی، HGB و MLP بر حسب واحد درصد برابر است با "
        + "، ".join(f"{100*extended.loc[f,'gain_mae']:+.3f}" for f in ["linear","hgb","mlp"])
        +" . علامت مثبت نشان‌دهندهٔ کاهش خطا و علامت منفی نشان‌دهندهٔ افزایش خطاست.")
    content=["# ارزیابی تکمیلی E5 روی تقسیم زمانی فاز سوم",
        "هدف، پیش‌بینی سهم امتیازهای یک و دو در نقدهای ششم تا پانزدهم هر والد در زمان نقد پنجم است. متن شامل آمار متن و بردار ۳۸۴بعدی E5 است. این آزمون قبلاً برای مسیر کلاسیک استفاده شده است. نتایج این گزارش ارزیابی روی یک مجموعهٔ مستقل تازه محسوب نمی‌شوند.",
        f"**مقایسهٔ اصلی.** اختلاف Macro MAE مدل خطی B2 منهای B2+T برابر {100*main_effect.gain_mae:+.3f} واحد درصد بود (بهبود منفی به معنی افزایش خطاست). بازهٔ ۹۵٪ از {100*main_effect.lower95:.3f} تا {100*main_effect.upper95:.3f} واحد درصد است. {verdict} با کنار گذاشتن ۱۴ والدِ آزمون که در بررسی اکتشافی پیشین دیده شده بودند، مقدار بهبود به {100*reduced.gain_mae:.3f} واحد درصد رسید.",
        "![اختلاف خطای مدل امتیازی با افزودن متن و بازه‌های ۹۵ درصد](primary_gain.png)",
        "## خطای مدل‌های تثبیت‌شده روی ۲۶٬۳۵۵ محصول",
        fmt(tab),"همهٔ مقادیر جدول روی سهم صفر تا یک محاسبه شده‌اند. RMSE و R² این جدول روی کل محصولات آزمون هستند. اعداد هر دسته در benchmark.csv آمده‌اند.",
        interpretation,
        "## ارزش افزودهٔ متن برای مقایسهٔ اصلی به تفکیک دسته",fmt(primary[["scope","gain_mae","lower95","upper95"]]),
        "## مقایسه‌های تکمیلی S و ST",fmt(gains.query("without=='S'")[["family","scope","gain_mae","lower95","upper95"]]),
        "## تفاوت بهبود بین دسته‌ها",fmt(diff[["category_a","category_b","difference","simultaneous_lower95","simultaneous_upper95"]]),
        f"از شش اختلاف بین‌دسته‌ای در مقایسهٔ اصلی، بازهٔ همزمان برای {len(stable)} اختلاف صفر را بیرون گذاشت. برآوردها به والدهای واجد شرایطِ این دوره و مدل‌های تثبیت‌شده مربوط‌اند.",
        "## الگوهای خطا",
        "برای هر دسته، از میان زیرگروه‌های دارای حداقل ۳۰ محصول، گروه دارای بزرگ‌ترین MAE مدل B2+T در جدول آمده است. گروه‌بندی برحسب هدف آینده فقط پس از پیش‌بینی انجام شده است. bias مثبت یعنی بیش‌برآورد سهم نقدهای منفی.",
        fmt(top[["category","axis","bin","n","mae_without","mae_with","bias_with","gain"]]),
        "نمونه‌های Electronics از رتبه‌بندی واقعی خطاها در مقایسهٔ اصلی",fmt(extremes[["ranking","parent_asin","y","pred_without","pred_with","gain"]]),
        "اختلاف‌ها توصیف می‌کنند که افزودن متن برای کدام محصولات پیش‌بینی را تغییر داده است. از آنها به تنهایی نمی‌توان علت نارضایتی یا کیفیت واقعی محصول را تعیین کرد.",
        "## زمان آموزش و توقف",fmt(timing),
        "زمان‌ها دیواری هر نامزدند و تعدادی از نامزدها هم‌زمان اجرا شدند. رسیدن به سقف مرحله، تضمین همگرایی نیست. جست‌وجو در سطح بودجهٔ اولیهٔ مصوب متوقف شد. هدف توسعه‌یافتهٔ ۶۹۶ نامزد در این نسخه اجرا نشده است.",
        "## بازتولید", "بودجهٔ مشترک ۸ نامزد به‌ازای هر خانواده، دسته و بازو استفاده شد. انتخاب بر اساس کمترین MAE اعتبارسنجی بود. هر ۳۵۲ نامزد در validation_trials.csv و ۴۴ انتخاب در selected_models.csv ثبت شده‌اند. دستورهای بازاجرا و تعریف بازوها در ../../README.md آمده است."]
    (OUT/"BENCHMARK_FA.md").write_text("\n\n".join(content)+"\n")
if __name__=="__main__":
    main()
