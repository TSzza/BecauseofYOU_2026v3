# Narrative NLP v5 语义增强与 20 篇小说实验报告

## 1. 本轮目标

本轮不是调整 JSON 外形，而是针对事件层级、叙事时间、人物共指、隐含情绪、跨事件情绪原因、人物别名和世界观语义七类问题增加确定性 NLP 候选层。所有不具备充分证据的结果必须保留为 candidate，并带有 `confidence`、`requires_review` 和原文证据，不能作为小说事实直接交给 Controller。

## 2. 算法升级

### 2.1 事件不再只等同于触发词

`SemanticEnricher._event_frames` 在 World Event 内建立语义帧。普通叙述为 `surface_event`；“想起、回忆、记得、梦见”等心理访问结构拆成 `mental_access` 和 `embedded_memory/recalled_event`，通过 `parent_frame_id` 表达嵌套。事件仍保留原始句和 source span，避免拆分后失去可追踪性。

该层能区分“当前想起”和“被想起的事件”，但尚不能依靠规则完整恢复任意句中的全部谓词论元和叙事层级。

### 2.2 叙事时间层

每个事件新增 `time.temporal_context`：

- `layer_id` 与 `depth` 表达主时间线和回忆层；
- `FLASHBACK`、`RETURN_TO_PARENT`、`COREFERENCE_TO_TIME_CONTEXT`、`CONTINUES` 表达篇章关系；
- `discourse_time_referent` 保存“多年前、那年”等证据；
- 指代不明或嵌套过深时设置 `requires_review=true`。

该结构可以约束 Designer，不应直接替代人工校验过的全局时间约束图。

### 2.3 篇章共指候选

系统维护最近五个角色 mention 的显著性、距离衰减和最近说话者，对“他、她、那个人、此人、自己”等生成最多三个候选。只有候选唯一或第一、第二候选分差达到阈值时才写入 `resolved_entity_id`；其余保留候选及分数。官职、亲属和身份称谓写入 `role_mentions`。

该结果比最近 mention 规则更可审计，但不是训练得到的中文文学共指模型，也不会把不确定代词强行写入 Character Line。

### 2.4 隐含情绪

除 `AffectAnalyzer` 的显式情绪词、行为和生理证据外，新增文学行为模式，例如收起信件后不再打开、默然低头、强笑、拂袖、长夜不寐和垂泪。输出写入 `affect.implicit_candidates`，包含候选解释、VAD、主体候选、原文 span，并固定标记 `fill_mode=infer`、`requires_review=true`。

因此该字段的语义是 emotion evidence + candidate interpretation，不是确定的人物内在状态。

### 2.5 跨事件 ECPE 候选

情绪事件向前检查最多八个事件，综合显式因果触发词、共享人物和篇章距离，区分：

- `cause`：存在显式因果证据；
- `candidate_cause`：局部候选原因；
- `background_condition`：距离更远的背景条件。

关系同时投影为 KG 的 `semantic_possible_emotion_cause` 边。它不会把共现事件、背景和真正原因全部合并成同一类确定因果。

### 2.6 别名与称谓

显式“又名、即、本名、原名、字、号、绰号”证据可进入 canonical 审核流程；官职、亲属、尊称和同姓邻近只进入 `title_alias_candidates` 或一般 alias candidate。精度优先：没有显式证据时不自动合并角色节点。

### 2.7 世界观断言

从事件证据中抽取八类断言：`institution`、`power`、`ritual`、`religion`、`taboo`、`resource`、`value`、`symbol`。每条断言包含类别、命中词、事件 ID、原句、置信度和是否需要 LLM 解释。该层覆盖制度与文化语境证据，但不会凭关键词自行生成完整社会运行规则。

## 3. 中文编码缺陷修复

实验中发现旧中文事件触发词存在编码污染，导致真实 UTF-8 中文句可能无法进入 World Event。本轮新增不依赖源文件编码显示的 Unicode 触发词和姓氏 overlay，并用 Unicode 转义测试覆盖中文回忆、隐含情绪和世界观抽取。修复前的 v5 批次已作废，最终数字来自修复后重新运行的完整 20 篇。

## 4. 20 篇真实实验

输入为 10 篇英文小说和 10 篇中文小说，均读取完整原文并重新生成 JSON。审计产物为 `semantic_batch_audit_v5.json`。

| 指标 | 最终数量 |
|---|---:|
| World Events | 130,125 |
| Plot Events | 115,879 |
| Plot 聚合减少量 | 14,246 |
| 带语义帧事件 | 130,125 |
| 嵌套回忆帧 | 844 |
| 明确 Flashback 事件 | 11 |
| 时间复核事件 | 322 |
| 共指 mention | 53,073 |
| 自动解决共指 | 5,261 |
| 需复核共指 | 47,812 |
| 隐含情绪候选 | 399 |
| 语义 ECPE 候选 | 2,394 |
| 显式因果 ECPE | 944 |
| 世界观断言 | 3,378 |
| 称谓别名候选 | 2,038 |
| canonical alias groups | 0 |
| 错误事件引用 | 0 |
| 证据 span 错误 | 0 |

`canonical_alias_groups=0` 不表示不存在人物别名，而表示这 20 篇中没有候选达到当前“显式等价证据才自动归一”的高精度门槛。把 2,038 个称谓候选直接合并会显著增加错误角色合并风险。

## 5. 测试

完整单元测试共 21 项，全部通过。新增中文防回归测试直接验证：

- 中文回忆句会产生 `embedded_memory` 和 `FLASHBACK`；
- 中文行为隐含情绪只作为 infer candidate；
- 中文朝廷、命令、婚礼、禁令和土地证据能进入事件并抽取对应世界观类别。

## 6. 能力边界

本轮把七类问题从“无结构或最近邻规则”推进到了“有证据、可追踪、区分确定与候选的语义层”，但没有人工 gold set，因此不能声称文学语义 precision/recall 达标，也不能声称倒叙、不可靠叙述、自由间接引语、古典典故、唯一共指和完整 ECPE 已被纯规则彻底解决。

给 Designer 的正确用法是：extract 字段作为原文证据，infer/candidate 字段作为待 LLM 复核的受约束候选；LLM 必须引用 `event_id` 和 `source_span` 后才能提升为设计事实。Controller 不应直接把 `requires_review=true` 的关系当作确定剧情边。
