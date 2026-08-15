# NLP-only Measurement Alignment

该目录实现实验中的 NLP-only 条件：复用 `narrative_nlp` v5 图谱，不调用 Designer 或任何大模型，使用确定性组合算法完成剧情事件与心理量表维度的语义对应。

## 算法

1. 直接读取原量表维度及题项，使用字符 1/2/3-gram 和英文 token 构建维度与单题原型。
2. 从 Plot Event 及成员 World Event 构建四个通道：正文语义、行为语义帧、情绪/ECPE证据、时间地点上下文。
3. 在量表和事件的联合语料上计算 TF-IDF。
4. 分通道计算余弦相似度，默认按 `0.50/0.20/0.20/0.10` 加权。
5. 按维度筛选超过固定阈值的前 K 个事件，再选择相似度最高的原题 ID。
6. 输出与 NLP+Agent 组相同的 `measurement_model`，并保存全部权重、阈值和方法版本。

该结果是可复现的候选对应，不代表心理测量效度成立。`requires_review` 始终为 `true`。

## 运行

```powershell
python -m nlp_only.run narrative_nlp\batch_results_zh_v5\01_狂人日记_鲁迅.json `
  game_design\questionnaires\mssmhs.json output\nlp-only.json
```
