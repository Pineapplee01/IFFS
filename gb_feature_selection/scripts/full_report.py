"""Render the audited full-data results without carrying over any pilot estimates."""
import json
import pandas as pd
from scripts.full_data import OUT
from scripts.full_audit import audit


def render():
    audit()
    path = OUT/'report'
    stats = pd.read_csv(path/'summary.csv')
    trace = pd.read_csv(path/'trace.csv')
    scores = pd.read_csv(path/'scores.csv')
    out = ['# a100 全量三折实验','',
           '只使用指定源目录中的两份原始文件。所有行各留出一次。主预算为 5，主指标为三折 Macro-F1 等权平均，± 后为折间样本标准差。各折共享训练数据，不作独立显著性推断。','',
           '## 数据与划分','',
           '|文件|行数|类别|候选字段|分组数|三折留出数|变换后留出向量在训练中出现的比例|',
           '|---|---:|---:|---:|---:|---|---|']
    for ds,file in [('X','X-IIoTID dataset.csv'),('Edge','edge.csv')]:
        card = json.loads((path/(ds+'.json')).read_text())
        a = pd.read_csv(path/'audit.csv').query('dataset==@ds')
        sizes = ' / '.join(map(str,a.heldout))
        match = ' / '.join(f'{v:.2%}' for v in a.vector_match)
        out.append(f"|{file}|{card['rows']}|{len(card['labels'])}|{len(card['fields'])}|{card['groups']}|{sizes}|{match}|")
    out += ['', 'X 按填补前数值向量分组。Edge 为 ML 表全部 15 类，按原始双向端点与端口组合分组，未拼接 DNN 表或从 PCAP 重建。DDoS_UDP 和 MITM 的 15712 行时间列格式异常，保留原表字段位置，组键只能作为代理。重复向量和列错位可能影响结果。划分组间零重叠不保证会话、设备或时段独立。未按类截断，未过滤 TCP，未沿用旧研究子集。','',
            '每折按训练中位数填补，训练 MinMax 变换，分位数至多十箱。分类器为 64 树 balanced 随机森林，输入按原始列序，种子 173 加折号。同一折同一字段集合复用分类器。首次选择采用全局互信息。robust 仅将构球输入改成中位数居中、四分位距缩放及 ±8 截断。基线与全字段不依赖构球尺度，只计算一次。','',
            '## 四模块与比较方法','',
            '|版本|粒球生成|候选编码|冗余控制|估计校正|','|---|---|---|---|---|',
            '|V0/V1/V2/V3|绝对纯度/Gain/BIC/Gini|球内二分|二值最小条件增益|无|',
            '|V4|Gain|全局分位数|球内二值控制|无|',
            '|V5/V6|Gain|全局分位数|统一编码|无/条件置换五次|',
            '|V7/V7_corrected|Gain|球内自适应|统一编码|无/条件置换五次|',
            '|geometry/equal_m/random|几何/同组数 K-means/打乱组号|全局分位数|统一编码|无|',
            '|absolute/bic/gini|对应停止规则|全局分位数|统一编码|无|',
            '|no_control|Gain|全局分位数|无|无|','',
            'fixed_ 前缀固定 CMIM 前四列，只选第五列。阈值和上轮一致，最小叶 32，深度 10，绝对纯度 0.93，Gain 阈值 0.07，Gini 阈值 0.01。并列按原列序取第一项。','',
            '## 五字段和全字段参照','',
            '|构球尺度|方法|X-IIoTID|Edge-IIoTset|','|---|---|---:|---:|']
    for (scale,m),sub in stats[(stats.k==5)|(stats.method=='all')].groupby(['scale','method']):
        cells = sub.set_index('dataset')
        out.append('|'+scale+'|'+m+'|'+'|'.join(f"{cells.loc[d,'f1']:.5f} ± {cells.loc[d,'sd']:.5f}" for d in ['X','Edge'])+'|')
    out += ['','## V5 第五步','',
            '|数据|尺度|折|叶球数|剩余熵 bit|最高分 bit|并列数|选择顺序|','|---|---|---:|---:|---:|---:|---:|---|']
    for r in trace.query("method=='V5' and step==5").itertuples():
        fields = scores[(scores.dataset==r.dataset)&(scores.fold==r.fold)&(scores.scale==r.scale)&
                        (scores.method=='V5')&(scores.k==5)].fields.item().replace('|',' → ')
        out.append(f'|{r.dataset}|{r.scale}|{r.fold}|{r.groups}|{r.residual_bits:.5f}|{r.score:.6f}|{r.ties}|{fields}|')
    out += ['','[汇总](summary.csv) · [逐折字段与指标](scores.csv) · [逐类召回](classes.csv) · [选择轨迹](trace.csv) · [组隔离审计](audit.csv) · [校验清单](checks.json)','',
            '详细字段、缺失数量与版本见 X.json 和 Edge.json。两个 fold.npy 向量以原 CSV 数据行顺序记录留出折。rare 为训练样本最少三个攻击类别的平均召回。只比较同一划分，旧子集分数不可与本表直接相减。']
    (path/'README.md').write_text('\n'.join(out)+'\n',encoding='utf8')


if __name__=='__main__':
    render()
