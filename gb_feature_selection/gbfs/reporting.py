"""Write auditable per-run CSV tables and one self-contained, offline HTML report."""
import csv
import json
from collections import Counter, defaultdict
from html import escape
from statistics import mean

from .datasets import sha256
from .protocol import write_json


def save_csv(path, rows):
    if rows:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def summarize(rows, keys, values):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    result = []
    for index, group in groups.items():
        item = dict(zip(keys, index))
        item["n"] = len(group)
        for name in values:
            if name in group[0]:
                item[name] = mean(float(r[name]) for r in group)
        result.append(item)
    return result


def frequencies(rows):
    counts = defaultdict(Counter)
    for r in rows:
        counts[r["method"], r["k"]].update(r["fields"].split("|"))
    return [dict(method=m, k=k, field=field, selected=n, runs=sum(c.values())//int(k),
                 fraction=n*int(k)/sum(c.values()))
            for (m, k), c in counts.items() for field, n in c.most_common()]


def export(folder, cfg, card, meta, tables):
    write_json(folder / "config.json", cfg)
    write_json(folder / "data_card.json", card)
    if "metrics" in tables:
        tables["comparison"] = summarize(tables["metrics"], ("method", "k", "model"),
            ("macro_f1", "balanced_accuracy", "accuracy", "far", "attack_recall"))
        tables["feature_frequency"] = frequencies(tables["selected_features"])
    if "mechanism" in tables:
        tables["comparison"] = summarize(tables["mechanism"], ("process", "method", "k"),
            ("shortlisted", "fixed_hit", "free_hit", "complete", "macro_f1"))
    for key, rows in tables.items():
        save_csv(folder / (key+".csv"), rows)
    meta["files"] = {p.name: sha256(p) for p in sorted(folder.iterdir()) if p.is_file()}
    write_json(folder / "run_meta.json", meta)
    render(folder, folder / "report.html")


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f4f6f6;color:#123249;
font:15px/1.6 system-ui,'Microsoft YaHei',sans-serif}header{background:#103448;color:white}
main,header>div{max-width:1210px;margin:auto;padding:24px 4%}
header p{color:#afdadb}h1{font-size:clamp(24px,4vw,36px);margin:8px 0}
h2{font-size:20px}em{font-style:normal;font-weight:600;letter-spacing:2px;color:#77d7bf}
section,details{margin:0 0 20px;background:#fff;border:1px solid #dfe6eb;border-radius:10px;padding:18px}
summary{font-weight:650;cursor:pointer}.scroll{overflow:auto;max-height:510px}
table{white-space:nowrap;border-collapse:collapse;text-align:right;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:8px 12px;border-bottom:1px solid #e3eaee}
th{background:#e5edf1;position:sticky;top:0}td:first-child,th:first-child{text-align:left}
tr.gb{background:#e5f6ee;color:#03624f;font-weight:650}tr:hover{background:#fff2d8}
a{color:#006b67}small{color:#506675}code{white-space:pre-wrap;overflow-wrap:anywhere}
"""
LABELS = {"method":"方法", "k":"字段数", "model":"模型", "n":"次数", "fold":"折号",
          "macro_f1":"Macro-F1", "far":"正常误报", "attack_recall":"攻击宏召回",
          "accuracy":"准确率", "balanced_accuracy":"平衡准确率", "winner":"胜出字段",
          "shortlist":"入围字段", "step":"步", "regions":"分区数", "fields":"所选字段",
          "shortlisted":"C 入围", "fixed_hit":"已知背景选中 C", "free_hit":"自主选中 C",
          "complete":"集齐目标组合", "process":"情景", "prefix":"已有字段", "score":"初筛分"}
PERCENT = {"macro_f1", "far", "attack_recall", "accuracy", "balanced_accuracy",
           "fixed_hit", "free_hit", "complete", "shortlisted"}


def html_table(rows):
    if not rows:
        return ""
    keys = list(rows[0])
    buf = ['<div class="scroll"><table><thead><tr>']
    buf.extend(f"<th>{escape(LABELS.get(k,k))}</th>" for k in keys)
    buf.append("</tr></thead><tbody>")
    for row in rows:
        buf.append('<tr class="gb">' if row.get("method") == "GB_local" or row.get("accepted") == "True" else "<tr>")
        for key in keys:
            val = row[key]
            if key in PERCENT and val not in ("True", "False"):
                val = f"{100*float(val):.3f}%"
            elif key == "score":
                val = f"{float(val):.5f}"
            buf.append(f"<td>{escape(str(val))}</td>")
        buf.append("</tr>")
    return "".join(buf) + "</tbody></table></div>"


def render(folder, target):
    meta = json.loads((folder / "run_meta.json").read_text(encoding="utf-8"))
    for name, digest in meta["files"].items():
        if name not in {"data_card.json", "config.json", "metrics.csv", "comparison.csv",
                        "feature_frequency.csv", "mechanism.csv", "selected_features.csv",
                        "candidate_scores.csv", "selection_trajectory.csv", "exchange.csv",
                        "validation_scores.csv"} or sha256(folder/name) != digest:
            raise ValueError(f"Unknown or changed input: {name}")
    card = json.loads((folder / "data_card.json").read_text(encoding="utf-8"))
    summary = read_csv(folder / "comparison.csv")
    scenario = "process" in summary[0]
    title = "已知背景与自主选列" if scenario else "固定预算下的字段选择"
    dataset = escape(card["dataset"])
    detail = ("已知背景检验给定锚点后能否选中 C。自主路径从空集出发，末列为自主路径在独立模拟样本上的 RF80 成绩。"
              if scenario else "同一模型和预算按测试折等权平均。CSV 中分数范围为 0 到 1，页面以百分数展示。")
    if "exchange.csv" in meta["files"]:
        detail += " 仅接受训练复核均分严格超过原组合的一次替换。"
    if card["dataset"] == "synthetic":
        detail += " 合成样例只用于流程和机制检查，不能外推至工业现场。"
    elif card["dataset"] == "csv":
        detail += " 自带的折号由输入方确定，请自行核查类别、会话和时间隔离。"
    if card.get("duplicate_vectors_across_folds"):
        detail += f' 检出 {card["duplicate_vectors_across_folds"]} 个跨折重复的完整候选向量。'
    parts = [f'<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width,initial-scale=1">',
             f'<title>{title}</title><style>{STYLE}</style><body><header><div>',
             f'<em>IFFS　/　GB-FS-CMZ</em><h1>{title}</h1><p>{dataset}　·　{escape(meta["command"])}',
             f'　·　{escape(meta["time_utc"][:10])}</p></div></header><main>',
             f'<section><h2>结果对照</h2><p>{escape(detail)}</p>{html_table(summary)}</section>']
    for f, desc in (("selected_features", "字段组合"), ("selection_trajectory", "候选和决策轨迹"),
                    ("validation_scores", "两个训练半组的四次复核"), ("feature_frequency", "字段入选频次"),
                    ("exchange", "一换一候选及复核均分"), ("candidate_scores", "全部初筛得分"),
                    ("mechanism", "逐种子命中与入选组合")):
        if f+".csv" in meta["files"]:
            rows = read_csv(folder/(f+".csv"))
            parts.append(f"<details><summary>{desc} · {len(rows)} 条</summary>")
            parts.append(html_table(rows[:300]))
            if len(rows) > 300:
                parts.append("<small>仅展示前 300 条，完整列表见同目录 CSV。</small>")
            parts.append("</details>")
    cfg = (folder / "config.json").read_text(encoding="utf-8")
    parts.append(f'<details><summary>运行配置</summary><pre><code>{escape(cfg)}</code></pre></details>')
    parts.append('<section><h2>数据与结果文件</h2>'+"　".join(
        f'<a href="{name}">{name}</a>' for name in [*meta["files"], "run_meta.json"]))
    parts.append("</section></main></body></html>")
    target.write_text("\n".join(parts), encoding="utf-8")
