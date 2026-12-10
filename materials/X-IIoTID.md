# X-IIoTID 数据集详细描述（论文陈述 × CSV 实测）

> **来源与核对方法**
> - 论文：Al-Hawawreh, M., Sitnikova, E., & Aboutorab, N. (2022). *X-IIoTID: A Connectivity-Agnostic and Device-Agnostic Intrusion Data Set for Industrial Internet of Things*. IEEE Internet of Things Journal, 9(5), 3962–3979. 本地文件：`C:/Users/p/AppData/Local/Temp/Zotero/drag/Al-Hawawreh 等 - 2022 - X-IIoTID ...pdf`（引文以 PDF 印刷页码标注）。
> - 数据：`G:/IFFS/datasets/X-IIoTID dataset.csv`，355,308,902 字节，逐行全量读取，未抽样。
> - 标注约定：文中"论文称"表示论文正文明确陈述；"实测"表示对本地 CSV 全量扫描所得。论文 Table I/II/III 在本 PDF 中为低分辨率位图，无法可靠 OCR 转录，因此特征逐列语义以 CSV 表头为准，并与论文第 III-D 节叙述交叉验证；不作猜测性转录。

---

## 0. 结论先行

1. **数据集规模与论文完全一致。** 本地 CSV 实测 **820,834 行 × 68 列**；论文声称 820,834 条实例、59 个特征（不含标签）、421,417 条正常 + 399,417 条攻击。实测 68 = 6 个标识字段 + 59 个特征 + 3 个标签层，三类数字全部对得上。
2. **标签是三层级、单向下包含的。** `class3`（2 类：Normal/Attack）⊂ `class2`（10 类：Normal + 9 类攻击阶段）⊂ `class1`（19 类：Normal + 18 种具体攻击）。`class1` 是文件里粒度最细的攻击标签，与论文 Table VI 的"18 类攻击"对应。
3. **有两个必须在建模前处理的坑。** ① 41 列的缺失值编码为字符串 `"-"` 而非空值，导致 40 个数值列被读成文本；② `Bad_checksum`、`is_SYN_with_RST` 两列全为 `False`，零方差。
4. **时间与日期字段存在系统性错位。** `Timestamp` 是 UTC 纪元秒，`Date` 是堪培拉本地日期（UTC+11）；约 93.5% 的行可用 +11h 解释，其余约 6.5%（约 5.3 万行）存在超出时区偏移的真实不一致。
5. **攻击按时间分段发生，随机划分会严重高估性能。** 18 类攻击集中在 7 个互不重叠的日期窗口（侦察 1/7–1/17、武器化 1/10–1/22、利用 1/23–1/28、横向移动 1/31–2/12、C&C 2/14–2/22、RDoS 2/24、数据外泄 2/25–2/27、篡改 3/2–3/7、勒索软件 3/23–3/27）。按课题一的评测目标，应采用按日期/会话分组划分，而非随机 K 折。

---

## 1. 数据集定位与产生背景

### 1.1 问题定位（论文称）

X-IIoTID 针对的是**工业物联网（IIoT）入侵检测数据稀缺**的问题。论文指出，既有数据集（KDD CUP 99、NSL-KDD、UNSW-NB15、CICIDS、Bot-IoT、N-BaIoT、SWaT 等）存在三类缺陷：

- 面向传统 IT 服务，缺少 IIoT 的 M2M/M2H/H2M 通信流与新型连接协议（CoAP、MQTT、WebSocket、Modbus/TCP）行为；
- 攻击分类体系不清晰，无法区分技术不同但目标相同的攻击（如 fuzzing、analysis、reconnaissance 被混为一类）；
- 依赖传感器测量值、执行器状态等**特定设备/协议参数**，难以跨厂商复用。

数据集的核心设计目标是 **connectivity-agnostic（连接无关）** 与 **device-agnostic（设备无关）**：特征不依赖具体应用协议内容、操作系统、程序或硬件，从而支持跨异构 IIoT 系统的通用检测模型。论文将 X-IIoTID 与 18 个既有数据集按 20 项判据比较，称其为唯一满足全部 20 项的数据集（论文第 IV 节，印刷页 3978）。

### 1.2 测试床（论文称）

- 名称：**Brown-IIoTbed**，部署于澳大利亚堪培拉新南威尔士大学（UNSW）IoT 实验室。
- 架构依据：工业互联网参考架构（IIRA），覆盖**边缘层**（物理设备 + 边缘计算）、**平台层**（云存储与分析）、**企业层**（服务与应用设备）三层，包含 M2M、M2H、H2M 连接。
- 设备与组件：PLC、I/O 模块、传感器、执行器、边缘网关（Raspberry Pi B+，64 GB 存储卡）、云代理、Web-SCADA/API、邮件服务器、移动客户端；边缘网关上运行开源主机 IDS **OSSEC**，并配有防火墙/路由器；内外网均部署 Kali Linux 攻击机。
- 真实性验证：以 IIRA 概念模型 + 统计方法验证；CPU/内存利用率 <50%，网络抖动 ≤30 ms，Modbus/TCP 平均响应约 10.49 ms（满足 <20 ms 推荐值）。

### 1.3 采集流程与工具（论文称，印刷页 3966–3969）

| 数据源 | 采集工具 | 说明 |
|---|---|---|
| 全量网络流量 | `dumpcap`（边缘网关） | 保存为 pcapng；所有接口、完整包长、带时间戳、无损；单次连续采集最长 2 小时 |
| 主机资源 | `SAR`（System Activity Reporter） | CPU 时间、I/O、内存、上下文切换、负载均值；按 **10 秒窗口**计算均值与标准差 |
| 主机告警日志 | OSSEC（在线模式） | JSON 告警日志，含规则等级、规则描述、解码器名 |
| 网络异常日志 | Zeek（原 Bro） | connection log 与 anomaly log |
| 主机事件日志 | 系统/授权/应用/访问日志 | 登录、文件活动、进程活动、物理读写、特权操作 |

- 采集周期：整体约 4 个月。正常流量 **2019-12-05 → 2020-03-23**（非连续，每天采集）；攻击流量 **2020-01-07 → 2020-03-27**，每个攻击场景重复多次。
- 最终构建：按时间戳、源 IP、服务、解码器名把网络流、Zeek 异常、OSSEC 告警、主机资源、事件日志关联（Algorithm 1），再随机抽取 421,417 正常 + 399,417 攻击形成最终版本。
- 降维观察：论文用 PCA/T-SNE 分析；PCA 取前 30 个主成分即可解释约 93% 方差（印刷页 3972）。

### 1.4 基线性能（论文称）

决策树（DT）在所有设定下最优：二分类 accuracy/recall/precision/F1 均为 **99.54%**；9 类（9 攻击 + 正常）accuracy 99.49%、recall 97.20%、F1 97.27%；18 类（18 攻击 + 正常）accuracy 99.45%、recall 93.54%、F1 93.80%。朴素贝叶斯最差（9 类 ACC 35.52%，18 类 ACC 47.08%）。

---

## 2. 攻击分类体系（论文九阶段 → CSV 十八类）

论文融合 CKC、Mandiant MALC、MITRE ATT&CK， distill 出面向 IIoT 的 9 阶段生命周期：侦察 → 武器化 → 利用 → 横向移动 → C&C → 数据外泄 → 篡改 → 加密勒索 → 勒索式 DoS。下表把论文的攻击描述与 CSV 中 `class1`→`class2` 的实际映射合并，**记录数为本地 CSV 全量实测**。

| 阶段（`class2`） | 具体攻击（`class1`） | 记录数 | 占攻击比例 | 论文中的实现描述 |
|---|---|---:|---:|---|
| Reconnaissance | Scanning_vulnerability | 52,852 | 13.24% | Nmap-vulners、Open-VAS 查 CVE 库，探测已知漏洞与配置错误 |
| Reconnaissance | Generic_scanning | 50,277 | 12.59% | Nmap 发 TCP/UDP 包探测端口、OS、服务 |
| Reconnaissance | Discovering_resources | 23,148 | 5.80% | 资源发现；CSV 中存在该类，论文正文未单列命名 |
| Reconnaissance | fuzzing | 1,313 | 0.33% | Zap 对 Node.js WebSocket API 发送随机/半合法数据 |
| Weaponization | BruteForce | 47,241 | 11.83% | Hydra 对边缘网关 Web 服务爆破 HTTP 会话，30 分钟 |
| Weaponization | insider_malcious | 17,447 | 4.37% | 恶意内部人员建立出站连接，从恶意站点下载载荷 |
| Weaponization | Dictionary | 2,572 | 0.64% | Hydra + 自定义字典爆破 SSH，超 1 小时，取得超级用户凭据 |
| Lateral _movement | MQTT_cloud_broker_subscription | 23,524 | 5.89% | 以 `#` 通配符订阅云代理，获取全部设备主题与测量值 |
| Lateral _movement | Modbus_register_reading | 5,953 | 1.49% | 利用 Modbus/TCP 无认证，读取 PLC 寄存器地址与范围 |
| Lateral _movement | TCP Relay | 2,119 | 0.53% | listener-to-listener 中继，经边缘网关访问不同网段的邮件服务器 |
| Exfiltration | Exfiltration | 22,134 | 5.54% | 压缩文件后经非 C&C 协议外传 PLC 配置、传感器数据、凭据、软件版本 |
| RDOS | RDOS | 141,261 | 35.37% | 经 CoAP 等 IIoT 应用协议发起的勒索式 DDoS，影响物理过程 |
| C&C | C&C | 2,863 | 0.72% | 基于常用端口/协议的隐蔽 DNS 隧道 |
| Tampering | False_data_injection | 5,094 | 1.28% | 向云端注入伪造传感器数据，破坏分析模型准确性 |
| Tampering | Fake_notification | 28 | 0.007% | 向运维人员发送伪造邮件告警/通知 |
| crypto-ransomware | crypto-ransomware | 458 | 0.11% | 定制勒索软件加密物理设备配置文件，威胁不付款即重启 |
| Exploitation | Reverse_shell | 1,016 | 0.25% | 利用前序载荷在边缘网关建立持久反向 TCP shell/后门 |
| Exploitation | MitM | 117 | 0.03% | 中间人攻击（论文引用 IBM X-Force：>35% 利用活动含 MitM） |
| **攻击合计** | **18 类** | **399,417** | **100%** | |

> 注意：`class2` 中的 `RDOS` 与 `crypto-ransomware` 是"阶段即攻击"的单类；`Lateral _movement` 含一个尾部空格，是原始标签拼写，代码中须原样匹配。`class1` 中 `insider_malcious`、`paket_rate`、`Succesful_login` 等均为原始数据拼写错误，不应"修正"后再做标签对齐。

---

## 3. CSV 物理结构与字段分组

### 3.1 总体

| 项 | 实测值 |
|---|---|
| 文件 | `X-IIoTID dataset.csv` |
| 大小 | 355,308,902 字节（约 338.8 MiB） |
| 行数 / 列数 | 820,834 / 68 |
| 存储类型 | 40 个数值列以文本（`str`）读入，因含 `"-"` 占位符；4 个布尔列、2 个 int 列、22 个文本列 |
| 完全重复行 | 6,222 行（0.76%） |
| 列数分解 | 6 标识 + 59 特征 + 3 标签 = 68，与论文"59 features (without labels)"及"67 features including three label levels"的叙述吻合（论文按 5 标识计） |

### 3.2 字段分组（按 CSV 出现顺序）

**A. 连接标识（6 列）**

| 列 | 实测类型 | 缺失 | 说明 |
|---|---|---:|---|
| `Date` | str | 331 | `d/m/YYYY`，本地日期（UTC+11），48 个不同日期 |
| `Timestamp` | str | 297（451 无法转数值） | UNIX 纪元秒，UTC；有效范围 2019-05-09 09:39:16 → 2020-03-07 08:30:03 |
| `Scr_IP` | str | 0 | 源 IP，36 个不同值 |
| `Scr_port` | str | 0 | 源端口，57,460 个不同值 |
| `Des_IP` | str | 0 | 目的 IP，96 个不同值 |
| `Des_port` | str | 0 | 目的端口，6,444 个不同值 |

**B. Zeek 连接基本特征（7 列）**

`Protocol`（tcp 51.45% / udp 48.20% / icmp 0.33% / `?` 154 行）、`Service`（17 种）、`Duration`（连接时长秒；实测中位数 0.0154 s，最大 9,331 s）、`Scr_bytes`、`Des_bytes`、`Conn_state`（1: 699,041；0: 121,793）、`missed_bytes`。

**C. TCP 标志与异常布尔特征（7 列）**

`is_syn_only`、`Is_SYN_ACK`、`is_pure_ack`、`is_with_payload`、`FIN or RST`、`Bad_checksum`、`is_SYN_with_RST`。其中 **`Bad_checksum` 与 `is_SYN_with_RST` 全表恒为 `False`（零方差）**。

**D. 包/字节计数（4 列）**

`Scr_pkts`、`Scr_ip_bytes`、`Des_pkts`、`Des_ip_bytes`。实测 `Scr_pkts` 中位数 2、最大 65,554；`Des_pkts` 中位数 1、最大 65,558。约 18.61% 的行在 D/E 组出现 `"-"`。

**E. 派生流量统计量（8 列）**

`total_bytes`、`total_packet`、`paket_rate`、`byte_rate`、`Scr_packts_ratio`、`Des_pkts_ratio`、`Scr_bytes_ratio`、`Des_bytes_ratio`。论文第 III-D 节明确说明由基础特征在包级与流级派生；实测 `total_bytes` 中位数 1,470 B、99 分位 2.17 MB、最大 39.16 MB；`byte_rate` 中位数 1.57×10⁵ B/s、最大 3.06×10⁸ B/s。

**F. 主机资源特征（24 列，SAR 10 秒窗口均值 + 标准差）**

| 资源 | 均值列 | 标准差列 | 语义 |
|---|---|---|---|
| user CPU time | `Avg_user_time` | `Std_user_time` | 用户态 CPU 时间 |
| nice CPU time | `Avg_nice_time` | `Std_nice_time` | 调整优先级进程 CPU 时间 |
| system CPU time | `Avg_system_time` | `Std_system_time` | 内核态 CPU 时间 |
| iowait | `Avg_iowait_time` | `Std_iowait_time` | I/O 等待 |
| idle | `Avg_ideal_time` | `Std_ideal_time` | 空闲（原文拼写 `ideal`） |
| tps | `Avg_tps` | `Std_tps` | 每秒磁盘传输 |
| rtps | `Avg_rtps` | `Std_rtps` | 每秒读请求 |
| wtps | `Avg_wtps` | `Std_wtps` | 每秒写请求 |
| load average 1 min | `Avg_ldavg_1` | `Std_ldavg_1` | 1 分钟负载均值 |
| memory used | `Avg_kbmemused` | `Std_kbmemused` | 已用内存 KB，均值约 9.14×10⁵ |
| processes/s | `Avg_num_Proc/s` | `Std_num_proc/s` | 每秒进程数 |
| context switch/s | `Avg_num_cswch/s` | `std_num_cswch/s` | 每秒上下文切换，均值约 3,944 |

**关键实测**：这 24 列是 10 秒窗口聚合值，**同一个窗口被复制到窗口内所有连接记录**。(`Avg_user_time`, `Std_user_time`) 组合仅 51,740 个不同取值，覆盖 820,834 行，重复率 99.37%。因此它们提供的是"窗口级背景状态"，不是"每条流的独立测量"，在按会话划分时尤其要注意窗口与标签的对齐。

**G. 告警与事件特征（9 列）**

| 列 | 实测分布 | 说明 |
|---|---:|---|
| `anomaly_alert` | TRUE 80,430（9.80%）；FALSE 740,250；`-` 154 | Zeek 异常日志按 Uid 关联，匹配记 1 |
| `OSSEC_alert` | 1: 42,015（5.12%）；0: 778,819 | 按时间戳 + 源 IP + 解码器名关联 |
| `OSSEC_alert_level` | 0/3/4/5/6/10 | 规则等级；0 表示无告警 |
| `Login_attempt` | 0/1 | 登录尝试事件 |
| `Succesful_login` | 0/1 | 成功登录事件（原文拼写） |
| `File_activity` | 0/1 | 文件活动 |
| `Process_activity` | 0/1 | 进程活动 |
| `read_write_physical.process` | 0/1 | 物理读写进程 |
| `is_privileged` | 0/1 | 特权操作 |

OSSEC 告警覆盖率极低且集中在少数攻击：BruteForce 中 24,506/47,241 行有告警（等级 5 或 10），Dictionary 1,182 行，Scanning_vulnerability 14,209 行（含 1,209 条等级 6），fuzzing 4 行；**正常类中也有 2,114 行被 OSSEC 误报**（等级 3/4/5）。其余 13 类攻击全部为 0。因此 OSSEC 两列不能作为主力特征，且会引入误报偏差。

Zeek `anomaly_alert` 的分布同样极不均衡：Exfiltration 99.92%、C&C 61.75%，但 Normal 也有 12.16% 为真；RDOS、Exploitation、Tampering、crypto-ransomware 为 0%。

**H. 标签（3 列）**

`class1`（19 值）、`class2`（10 值）、`class3`（2 值）。层级关系见第 2 节与第 4 节。

---

## 4. 标签体系与层级核对

三层标签严格单向包含，实测交叉表无任何冲突：

| `class3` | `class2` | `class1` |
|---|---|---|
| Normal (421,417) | Normal (421,417) | Normal (421,417) |
| Attack (399,417) | RDOS (141,261) | RDOS (141,261) |
| Attack | Reconnaissance (127,590) | Scanning_vulnerability 52,852 / Generic_scanning 50,277 / Discovering_resources 23,148 / fuzzing 1,313 |
| Attack | Weaponization (67,260) | BruteForce 47,241 / insider_malcious 17,447 / Dictionary 2,572 |
| Attack | Lateral _movement (31,596) | MQTT_cloud_broker_subscription 23,524 / Modbus_register_reading 5,953 / TCP Relay 2,119 |
| Attack | Exfiltration (22,134) | Exfiltration (22,134) |
| Attack | Tampering (5,122) | False_data_injection 5,094 / Fake_notification 28 |
| Attack | C&C (2,863) | C&C (2,863) |
| Attack | Exploitation (1,133) | Reverse_shell 1,016 / MitM 117 |
| Attack | crypto-ransomware (458) | crypto-ransomware (458) |

正常/攻击比例 **421,417 : 399,417 ≈ 51.34% : 48.66%**，整体近似平衡；但在细粒度层面高度不平衡：最大类 RDOS 141,261 条，最小类 Fake_notification 仅 28 条，二者相差约 5,045 倍；RDOS 一类即占全部攻击记录的 35.37%。这是论文 ACC 主指标掩盖的关键问题，也直接支持课题一采用 Macro-F1 与少数类召回的评测设计。

---

## 5. 实测数据分布

### 5.1 协议与服务

| 协议 | 行数 | 占比 | | 服务（Top 8） | 行数 | 占比 |
|---|---:|---:|---|---|---:|---:|
| tcp | 422,334 | 51.45% | | http | 237,738 | 28.96% |
| udp | 395,620 | 48.20% | | dns | 222,713 | 27.13% |
| icmp | 2,726 | 0.33% | | coap | 167,236 | 20.37% |
| `?` | 154 | 0.02% | | other | 83,699 | 10.20% |
| | | | | websocket | 58,462 | 7.12% |
| | | | | mqtt | 17,121 | 2.09% |
| | | | | https | 9,517 | 1.16% |
| | | | | modbus | 6,525 | 0.79% |

### 5.2 攻击与协议的对应（实测）

- **RDOS**：141,257/141,261 为 UDP，其中 140,866 走 CoAP —— CoAP 流量几乎完全被 RDoS 主导。
- **C&C**：1,831 行 UDP/DNS + 1,032 行 ICMP（DNS 隧道特征）。
- **横向移动**：MQTT 11,790、Modbus 5,953、HTTPS 5,867、TCP relay 2,119 等，体现跨层移动。
- **Exfiltration**：22,133/22,134 为 TCP/HTTP。
- **Weaponization**：BruteForce 全部 TCP/HTTP；Dictionary 全部 TCP/SSH。
- **Tampering（False_data_injection）**：5,094 行全部走 MQTT。
- **crypto-ransomware**：304 行 TCP + 154 行协议字段为 `?`。

### 5.3 各类流的规模中位数（实测，已剔除 `"-"`）

| 类别 | 中位时长 (s) | 中位总字节 | 中位包数 | 中位包速率 (pkt/s) |
|---|---:|---:|---:|---:|
| Normal | 0.0033 | 848 | 8 | 2,894 |
| RDOS | 27.81 | 2,476 | 2 | 0.099 |
| Scanning_vulnerability | 0.0007 | 100 | 2 | 4,640 |
| Generic_scanning | 0.0002 | 84 | 2 | 10,990 |
| BruteForce | 0.2085 | 1,478 | 11 | 52.75 |
| MQTT_cloud_broker_subscription | 0.0005 | 200 | 4 | 4,090 |
| False_data_injection | 20.03 | 4,940 | 32 | 1.597 |
| Exfiltration | 0.0945 | 16,440 | 15 | 170 |
| Modbus_register_reading | 1.297 | 60,480 | 809 | 627 |
| C&C | 56.71 | 73,740 | 255 | 4.445 |
| fuzzing | 24.46 | 112,600 | 73 | 11.38 |
| Reverse_shell | 27.53 | 330,600 | 228 | 8.753 |

扫描类以"极短、极少包、高速率"为特征；RDoS 以"长时长、每流仅 2 包、极低速率"为特征；C&C 与 Reverse_shell 以"长连接 + 大字节"为特征。这些差异说明流级统计量本身具备较强区分力，也解释了论文中 DT 在二分类上接近满分的结果。

### 5.4 时间覆盖（实测）

`Date` 列覆盖 **2019-12-12 → 2020-03-27**，共 48 个有数据的日期，非连续。攻击类型按日期高度分块：

| 日期窗口 | 主导攻击 |
|---|---|
| 2020-01-07 ~ 01-09 | Reconnaissance（Generic_scanning 主） |
| 2020-01-10 ~ 01-22 | Weaponization（BruteForce、Dictionary、insider） |
| 2020-01-23 ~ 01-28 | Exploitation |
| 2020-01-31 ~ 02-12 | Lateral movement |
| 2020-02-14 ~ 02-22 | C&C（DNS 隧道） |
| 2020-02-24 | RDOS（单日 141,261 条） |
| 2020-02-25 ~ 02-27 | Exfiltration |
| 2020-03-02 ~ 03-07 | Tampering |
| 2020-03-23 ~ 03-27 | crypto-ransomware（仅 154 条） |

正常流量几乎每天都有，且单独有两天纯正常数据（2019-12-12：10,868 条；2019-12-16：94,639 条）。

---

## 6. 数据质量问题与处理建议（实测）

### 6.1 `"-"` 占位符

41 列含 `"-"`，最严重的列：

| 列 | `"-"` 数 | 占比 |
|---|---:|---:|
| `total_bytes`, `Scr_bytes_ratio`, `Des_bytes_ratio` | 223,872 | 27.27% |
| `Scr_bytes`, `Des_bytes`, `paket_rate`, `byte_rate` | 223,871 | 27.27% |
| `Scr_pkts`, `Scr_ip_bytes`, `Des_pkts`, `Des_ip_bytes`, `total_packet`, `Scr_packts_ratio`, `Des_pkts_ratio` | 152,743 | 18.61% |
| `Duration` | 75,761 | 9.23% |
| `Avg_kbmemused`, `Std_kbmemused` | 634 | 0.08% |

处理：`df = pd.read_csv(path, na_values=["-"])` 或读入后 `replace("-", np.nan)`，再对 40 个数值列 `pd.to_numeric(errors="coerce")`。转换后仍有少量异常字符串（如 `Avg_user_time` 20 处、`Scr_ip_bytes` 1 处），应显式检查。

### 6.2 时间字段不一致

- `Timestamp` 有效范围 2019-05-09 → 2020-03-07，`Date` 范围 2019-12-12 → 2020-03-27。论文声称采集期为 2019-12 → 2020-03，**`Timestamp` 的最小值明显早于采集期**。
- `Date` 与 UTC 日期的一致性：75.4% 相同、18.6% 相差 +1 天（符合 UTC+11 跨日），二者合计 93.5% 与 +11h 时区偏移一致；剩余约 6.5%（约 5.3 万行）出现 -2 天、+4 天、+146 天、+168 天、+303 天等无法用时区解释的偏差。
- 451 行 `Timestamp` 缺失、332 行 `Date` 无法解析、154 行 `Protocol = ?` 且 `anomaly_alert = -`（疑似整行损坏）。

处理：以 `Timestamp` 为唯一时间轴，舍弃 `Date` 或仅作辅助校验；按日期分组划分时，用 `pd.to_datetime(Timestamp, unit="s", utc=True)` 重建。

### 6.3 零方差与近确定性字段

- `Bad_checksum`、`is_SYN_with_RST`：全表 `False`，应剔除。
- `Scr_IP`：对 `class3` 的单向纯度达 **98.96%**——源 IP 几乎直接决定正常/攻击。虽然论文强调设备无关，但原始 CSV 保留了 IP，实际建模若不过滤会造成严重的"IP 捷径"和跨部署失效。论文在预处理阶段说明会移除 IP 与端口；使用该 CSV 时必须自行执行。
- 同理 `Des_IP`、`Scr_port`、`Des_port` 属会话标识，通常不应作为特征。

### 6.4 重复与窗口冗余

- 完全重复行 6,222 条（0.76%），可按需要去重。
- 主机资源 24 列在 10 秒窗口内重复填充，有效独立观测数为数万级而非 82 万级；按会话/时间分组时不能把这些列当作独立样本信息。

### 6.5 告警特征覆盖不足

OSSEC 仅覆盖 4 类攻击（且有 2,114 条正常误报），Zeek anomaly 在 4 类攻击中恒为假。这类特征方差低、偏倚高，适合作为辅助视图，不宜进入固定预算的小特征子集。

---

## 7. 论文陈述与本地 CSV 的核对结论

| 核对项 | 论文陈述 | 本地 CSV 实测 | 结论 |
|---|---|---|---|
| 实例数 | 820,834 | 820,834 | 一致 |
| 特征数 | 59（不含标签）；67 含三层标签 | 68 列 = 6 标识 + 59 特征 + 3 标签 | 一致（计数口径差 1 个标识列） |
| 正常/攻击数 | 421,417 / 399,417 | 421,417 / 399,417 | 完全一致 |
| 攻击种类 | 18 类、9 大类 | `class1` 18 类攻击；`class2` 9 类攻击 | 一致 |
| 标签层级 | 3 级 | `class1`/`class2`/`class3`，无冲突 | 一致 |
| 采集期 | 2019-12-05 → 2020-03-23（正常）; 2020-01-07 → 2020-03-27（攻击） | `Date` 2019-12-12 → 2020-03-27；最早正常日 12-12 | 大体一致，起始日差 7 天；`Timestamp` 最小值异常 |
| 多源视图 | 流量 + 主机资源 + 日志 + 告警 | B–G 六组字段均存在 | 一致 |
| 10 秒窗口 | SAR 按 10 s 窗口取均值/标准差 | 主机特征重复率 99.37%，窗口结构明显 | 一致 |

**读取限制说明**：论文 Table I（网络特征）、Table II（主机特征）、Table III（观测统计）在所提供的 PDF 中作为位图嵌入，分辨率不足以可靠逐字转录；因此本描述不对这三个表的单元格内容作转录，字段语义以 CSV 表头 + 论文第 III-D/E 节正文为依据。Table III 的统计量由本地 CSV 全量重算替代。

---

## 8. 对课题一（粒球特征选择 × 工业 IIoT × 固定预算）的直接含义

1. **必须做的预处理清单**：`na_values=["-"]` → 数值转换 → 删除 `Bad_checksum`、`is_SYN_with_RST` → 删除全部 IP/端口标识 → 以 `Timestamp` 重建时间 → 决定 6,222 条重复行是否去除。
2. **划分协议要写成可复现规则**：按日期分组（如 GroupKFold by date 或按攻击阶段留一），避免随机 K 折把同一攻击实验的流量同时放进训练与测试。这在本文数据上尤其关键，因为每类攻击只出现在少数几天。
3. **主指标**：Macro-F1 + 18 类召回 + 正常类误报率；ACC 在 51:49 的整体比例下会给出过于乐观的印象，而 RDOS 一类占攻击的 35.39%，会主导 micro 平均。
4. **固定预算比较的字段池**：59 个特征中，24 个主机资源列有效基数低、9 个告警/事件列覆盖稀疏、2 个零方差；真正稳定的流级候选约 20 余列。这正好构成"预算 5/10/15"这类固定字段实验的合理候选空间。
5. **可复核的脚本**：`G:/IFFS/utils/describe_xiiotid.py` ~ `describe_xiiotid4.py`，完整统计输出在 `utils/xiiotid_profile.json` 与 `utils/xiiotid_profile2.json`。
