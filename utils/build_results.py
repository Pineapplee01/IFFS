"""Compute headline tables and six self-contained SVG figures from the archived folds."""
import argparse
import csv
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "gb_feature_selection/verified/03_gb_local/results"
PANEL = ("profile", "ton", "wustl", "edge", "farm", "cic", "unsw")
NAMES = ("X-IIoTID", "TON_IoT", "WUSTL", "Edge", "Farm", "CIC", "UNSW")
MAIN = PANEL[:5]
FOCUS = ("GB_local", "CMIM6_split", "KM_local", "Blind_local")
COLORS = ("#007568", "#bc542e", "#3764aa", "#795199")
INK, MUTED, TEAL = "#112f43", "#476376", COLORS[0]


def load(name):
    with (DATA / (name+".csv")).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compute(folder):
    by = defaultdict(list)
    for r in load("rf5"):
        by[r["method"], r["dataset"]].append(r)
    def metric(m, d, key="F1"):
        group = by[m,d]
        if len(group) != 15:
            raise ValueError((m, d, key))
        return mean(float(r[key]) for r in group)
    methods = sorted({m for m, d in by})
    paths = {(r["method"], r["dataset"], r["repeat"], r["fold"]):
             set(r["ids"].split(",")) for r in load("orders5")}
    rank = []
    for m in methods:
        delta = [metric("GB_local", d) - metric(m, d) for d in MAIN]
        equal = sum(paths[m,d,str(i),str(f)] == paths["GB_local",d,str(i),str(f)]
                    for d in MAIN for i in range(5) for f in range(3))
        rank.append(dict(method=m, f1_pct=mean(metric(m, d) for d in MAIN),
                         far_pct=mean(metric(m, d, "FAR") for d in MAIN),
                         attack_macro_recall_pct=mean(metric(m,d,"atkrec") for d in MAIN),
                         gb_minus_method_pp=mean(delta), gb_source_wins=sum(x>1e-9 for x in delta),
                         tied_sources=sum(abs(x)<=1e-9 for x in delta), same_set_of_75=equal))
    rank.sort(key=lambda r: -r["f1_pct"])
    save(folder/"ranking_rf5.csv", [dict(rank=i+1, **r) for i,r in enumerate(rank)])
    save(folder/"by_source.csv", [dict(dataset=d, method=m, f1_pct=metric(m,d),
         gb_minus_method_pp=metric("GB_local",d)-metric(m,d)) for d in PANEL for m in methods])
    values = defaultdict(list)
    for r in load("review"):
        if r["dataset"] in MAIN:
            values[r["method"], int(r["k"]), r["model"]].append(float(r["F1"]))
    curves = {}
    for (m,k,det), scores in values.items():
        if len(scores) != 75:
            raise ValueError("Incomplete budget table")
        curves[m,k,det] = mean(scores)
    save(folder/"budgets.csv", [dict(method=m, k=k, model=model, f1_pct=curves[m,k,model])
         for m,k,model in sorted(curves)])
    return curves, metric, {r["method"]:r for r in rank}


class Figure:
    def __init__(self, category, title, sub, height):
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}" '
                      f'viewBox="0 0 1200 {height}" role="img"><title>{escape(title)}</title>',
                      f'<desc>{escape(sub)}</desc>',
                      '<style>text{font-family:Inter,"Noto Sans CJK SC","Microsoft YaHei",sans-serif;'
                      'font-variant-numeric:tabular-nums}</style>']
        self.rect(0, 0, 1200, height, "#f6f9fb", 16)
        self.rect(36, 27, 6, 19, TEAL, 3)
        self.text(54, 42, "IFFS     /     GB-FS-CMZ     /     "+category, 16, TEAL, 700)
        self.text(36, 86, title, 30, INK, 700)
        self.text(36, 119, sub, 18, MUTED)

    def rect(self,x,y,w,h,color,radius=0):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{color}"/>')

    def text(self,x,y,s,size=18,color=INK,weight=400,anchor="start"):
        self.parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                          f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>')

    def line(self,x1,y1,x2,y2,color="#d8e4ea",width=1):
        self.parts.append(f'<path d="M{x1} {y1}L{x2} {y2}" stroke="{color}" stroke-width="{width}"/>')

    def dot(self,x,y,color,r=6):
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')

    def save(self,folder,name):
        folder.mkdir(exist_ok=True, parents=True)
        (folder/(name+".svg")).write_text("\n".join(self.parts+["</svg>"])+"\n",encoding="utf-8")


def budget(folder, curves):
    fig = Figure("01    FIELD BUDGET", "从两个字段增加到五个字段",
                 "五个工业与物联网来源等权平均   /   RF80 外折 Macro-F1（%）   /   每个点 75 折", 562)
    def ys(value):
        return 466 - (value-56)*25
    for v in range(56, 69, 2):
        fig.line(83,ys(v),610,ys(v))
        fig.text(65,ys(v)+6,v,16,MUTED,400,"end")
    for k in range(2,6):
        fig.text(100+163*(k-2),499,str(k)+" 列",18,MUTED,500,"middle")
        fig.text(838+90*(k-2),193,f"k = {k}",16,MUTED,600,"middle")
    for i, (method, color) in enumerate(zip(FOCUS,COLORS)):
        cy = 236+52*i
        fig.rect(634,cy-28,534,43,"#dcefe9" if i==0 else "#ffffff",6)
        fig.dot(654,cy-6,color)
        fig.text(671,cy,method,17,INK,600)
        for k in range(2,6):
            v = curves[method,k,"RF"]
            x = 100+163*(k-2)
            if k>2:
                fig.line(x-163,ys(curves[method,k-1,"RF"]),x,ys(v),color,2.6)
            fig.dot(x,ys(v),color,7-i)
            fig.text(838+90*(k-2),cy,f"{v:.3f}",17,color,600,"middle")
    fig.text(636,456,"线条重合时以右表为准。",16,MUTED)
    fig.text(36,538,"同一训练路径截取前 k 列，外折只用于评估。不同预算下，排名会发生变化。",17,MUTED)
    fig.save(folder,"budget_curve")


def sources(folder, metric):
    fig = Figure("02    SOURCES", "不同来源上，局部初筛能带来多少改善？",
                 "固定五列与 RF80   /   左列为 GB_local 的 Macro-F1（%）   /   彩色格为 GB_local 减去对照的百分点差", 640)
    methods = ("MI", "CMIM6_split", "KM_local", "Blind_local", "GBNRS-Omega")
    for i,name in enumerate(("来源","GB_local")+methods):
        fig.text(112+i*162,168,name,17,INK,650,"middle")
    for i,d in enumerate(PANEL):
        y = 187+i*54+(10 if i>=5 else 0)
        fig.text(112,y+29,NAMES[i],18,INK,600,"middle")
        v=metric("GB_local",d)
        fig.text(274,y+29,f"{v:.3f}",19,INK,650,"middle")
        for j,m in enumerate(methods):
            delta = v-metric(m,d)
            x=436+162*j
            positive=delta>0
            bg=("#d2efe6" if positive else "#f9e4d9") if delta else "#e4eaee"
            fig.rect(x-76,y,152,45,bg,6)
            fig.text(x,y+29,f"{delta:+.3f}" if delta else "0.000",18,
                     (TEAL if positive else "#9d4124") if delta else MUTED,600,"middle")
    fig.line(36,456,1164,456)
    fig.text(36,614,"每行 15 个外折。前五行为主组，后两行为通用网络补充。GBNRS-Omega 为固定预算适配版。",17,MUTED)
    fig.save(folder,"dataset_comparison")


def heatmap(folder):
    fig=Figure("03    SELECTION STABILITY", "哪些字段在不同划分中反复出现？",
               "GB_local   /   五列路径中入选次数最多的五项   /   深色表示更频繁   /   同次数按原列号排序",738)
    for j in range(5):
        fig.text(247+204*j,164,f"TOP {j+1}",15,MUTED,650,"middle")
    rows=load("selection_frequency")
    for i,d in enumerate(PANEL):
        y=180+i*72
        fig.text(32,y+39,NAMES[i],17,INK,600)
        for j,r in enumerate([r for r in rows if r["dataset"]==d][:5]):
            n=int(r["selected"])
            x=247+204*j
            field=r["field"]
            bg=("#00685f" if n>=14 else "#248077" if n>=10 else "#b4e0d6" if n>=7 else "#e0efed")
            fg="#fff" if n>=10 else INK
            fig.rect(x-99,y,198,65,bg,7)
            fig.text(x,y+24,field,min(16,284/max(1,len(field))),fg,500,"middle")
            fig.text(x,y+51,f"{n} / 15",19,fg,700,"middle")
    fig.text(36,714,"入选频次衡量稳定性。每折使用自己的五列组合，图中每行的五个高频字段未作为固定组合重新评估。",17,MUTED)
    fig.save(folder,"feature_heatmap")


def ablation(folder,rank):
    fig=Figure("04    CONTROLS", "保持六个候选和相同复核器，替换提名规则",
               "主组五来源   /   五列 RF80   /   中间为各方法相对 GB_local 的 Macro-F1 差值（百分点）",626)
    names = ["MI6_split","mRMR6_split","JMI6_split","CMIM6_split","GB_local","KM_local","Blind_local"]
    for x,s in [(36,"提名规则"),(282,"Macro-F1（%）"),(765,"相对差值"),(1030,"同一字段集合")]:
        fig.text(x,170,s,17,MUTED,600,"start" if x==36 else "middle")
    for i,m in enumerate(names):
        y=212+i*51
        row=rank[m]
        fig.rect(32,y-26,1136,43,"#dcefe9" if i==4 else "#fff",4)
        fig.text(46,y+1,m,18,INK,600)
        fig.text(282,y+1,f"{row['f1_pct']:.3f}",18,INK,600,"middle")
        delta=-row["gb_minus_method_pp"] or 0
        color=TEAL if delta>=0 else "#b14f2e"
        end=800+196*delta
        fig.line(800,y-26,800,y+17,"#8da3b0")
        fig.rect(min(800,end),y-13,abs(end-800),16,color,2)
        fig.text(end+(9 if delta>=0 else -9),y+1,f"{delta:+.3f}",17,color,600,
                 "start" if delta>=0 else "end")
        fig.text(1030,y+1,str(row["same_set_of_75"])+" / 75",18,INK,600,"middle")
    fig.text(36,596,"最右列统计与 GB_local 最终五字段集合相同的外折数，忽略进入顺序。各方法自第二列开始允许路径分歧。",17,MUTED)
    fig.save(folder,"ablation")


def flow(folder):
    fig=Figure("05    GB-LOCAL", "从局部互补信息到五字段组合",
               "首列和候选提名只访问外层训练数据。两个半组交换拟合和验证角色，每个候选获得四个复核分数。",540)
    blocks=[("首列","全训练折 MI 最大","固定当前已选字段 S"),
            ("两个训练半组","分别在 S 上建球","按球容量加权条件信息"),
            ("六个候选","保留全局 MI 首位","补入局部排序前五项"),
            ("训练内复核","ExtraTrees 及 LR","四次 Macro-F1 取均值")]
    for i,(title,a,b) in enumerate(blocks):
        x=36+i*289
        fig.rect(x,165,258,155,INK if i==3 else "#deefed",12)
        fig.text(x+20,202,"0"+str(i+1)+"   "+title,21,"white" if i==3 else TEAL,700)
        for j,txt in enumerate((a,b)):
            fig.text(x+20,249+32*j,txt,17,"#ebffff" if i==3 else INK)
        if i<3:
            fig.text(x+273,251,"→",23,TEAL,700,"middle")
    fig.parts.append('<path d="M1032 320V369H454V325M445 336L454 325L463 336" fill="none" stroke="#007568" stroke-width="2.5"/>')
    fig.text(737,400,"加入胜出字段，未达预算时返回第二步",18,TEAL,650,"middle")
    fig.rect(36,434,1125,72,"#fff",10)
    fig.text(61,479,"达到预算",21,TEAL,700)
    fig.text(205,478,"冻结列集     →     重新训练检测器     →     在外折计算 Macro-F1、正常误报和攻击宏召回",19,INK,550)
    fig.save(folder,"algorithm_flow")


def progress(folder):
    fig=Figure("06    RESEARCH HISTORY", "八个阶段，四个逐步收窄的问题",
               "由早期单源验证走向七源比较，再追踪同一候选的提名、复核和组合收益。",597)
    for i,(title,a,b) in enumerate([
        ("初版与七源基准","01   V1 至 V3 检验局部增益和冗余","02   统一来源、检测器和字段预算"),
        ("候选与分区","03   V4 至 GB_local 引入提名与复核","04   匹配分区数，检验纯度停止的贡献"),
        ("互补与替换","05   锁定易混攻击对和局部区域","06   追踪换列后对五列终点的影响"),
        ("复验与交换","07   复验 TrustLab 和已知背景互补性","08   比较实际交换与事后最优上限")]):
        y=185+i*106
        if i<3:
            fig.line(59,y,59,y+106,"#8bbfb9",3)
        fig.dot(59,y,TEAL,9)
        fig.text(91,y+8,title,22,INK,700)
        fig.rect(337,y-31,819,87,"#fff",8)
        fig.text(363,y+2,a,19,TEAL,600)
        fig.text(363,y+35,b,18,MUTED)
    fig.save(folder,"research_progress")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"materials")
    args=p.parse_args()
    curves,metric,rank=compute(args.out/"tables")
    folder=args.out/"figures"
    budget(folder,curves)
    sources(folder,metric)
    ablation(folder,rank)
    heatmap(folder)
    flow(folder)
    progress(folder)
    print("Generated six figures and three tables")


if __name__=="__main__":
    main()
