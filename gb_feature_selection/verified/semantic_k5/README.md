# 全量三折五字段诊断

服务器目录为 runs/full3_20261230_005115_79259。summary.csv、两个 scores.json 及六份 audit.json 来自 --diagnostic。geometry.csv 整理自服务器独立配对运行的标准输出，可用 --pair 复跑。详见 [方法与入口](../../docs/semantic_cv.md)。

固定前四项用同折 CMIM，只有第五步使用各自分组。X 的几何分组相对 CMIM 的逐折 Macro-F1 变化为 +7.347、−1.149、+0.320 个百分点。几何组数 93/108/102，监督组数 1/16/20。equal_m 和 random 匹配监督组数，不能据此判断几何粒球优于同粒度 K-means。Edge 四种分组均选择 http.request.version。

完整五步 V5 配对只改变构球输入，分类器及信息码一致。双表示在 X 上一平一胜一负，Edge 完全相同。不能据此声称双表示带来性能优势。未对其他预算、风险字段或旧名单差异做归因。
