# Narrative NLP v5：双索引知识图谱语义预处理规范

本文档是当前 `narrative_nlp` 的完整工程说明。系统位于 Designer Agent 之前，使用可重复执行的 NLP 方法，将一部原小说转换为带证据的 World Line、Character Lines、Plot Events、情绪信息和知识图谱。v5 在 v4 的结构化抽取基础上，增加嵌套事件帧、叙事时间层、篇章共指候选、隐含情绪候选、扩展 ECPE、称谓别名候选和世界观断言。

该模块不调用大模型。它的职责是提供“原文证据 + 确定性抽取 + 有边界的语义候选”，而不是替代 Designer 对小说含义、游戏适配和心理测量适配的理解。任何不能由原文和规则唯一确定的关系均保留为 candidate，并记录 `confidence`、`fill_mode`、`requires_review` 和证据位置。

## 1. 系统定位

### 1.1 输入

- 一部完整小说的 UTF-8 文本；
- `source_id`，用于建立跨字段一致的来源标识；
- 文本可以包含 Project Gutenberg 头尾，流水线会识别正文边界。

### 1.2 输出

- World Line：按叙事顺序组织的 World Events 和聚合后的 Plot Events；
- Character Lines：每个确认人物沿事件顺序形成的行动、感知和情绪状态线；
- Knowledge Graph：人物、地点、事件、Plot Event、未命名角色及候选关系；
- Semantic Candidate Layer：事件层级、时间层、共指、隐含情绪、ECPE 和世界观候选；
- Designer handoff：明确指出必须由 LLM 继续完成的字段及证据政策。

### 1.3 设计原则

1. 可追溯：抽取结果必须能通过 `source_span` 回到原小说。
2. 不伪造确定性：规则推断、歧义关系和文学解释不能冒充原文事实。
3. 双线共享事件：World Line 和 Character Lines 复用同一 `world_event_id`。
4. 层级分离：World Event 保存细粒度证据，Plot Event 表示情节级聚合。
5. LLM 后置：NLP 先建立证据骨架，Designer/LLM 再补全语义和适配字段。

## 2. 端到端数据流

```text
原小说 UTF-8 文本
 -> _book_body
      去除 Gutenberg 头尾，保留正文在原文中的 offset
 -> _sentences
      中英文句切分，生成 sentence_index 和 source span
 -> _extract_times
      章节、绝对时间、相对时间、季节、昼夜和篇章时间候选
 -> _extract_entities
      人物、地点和专名 mention
 -> _extract_character_candidates
      未达到确认阈值的人物名称候选
 -> _extract_events
      动作、时间或情绪证据触发 World Event
 -> _order_events
      使用可用时间约束排序，否则保留篇章顺序
 -> SemanticEnricher.enrich
      嵌套事件帧、时间层、共指、隐含情绪、扩展 ECPE、世界观断言
 -> _link_cross_event_causes
      v4 兼容的局部情绪原因候选
 -> _resolve_character_identities
      canonical alias、一般 alias、称谓 alias、未命名角色链
 -> _merge_plot_events
      World Events 聚合为可追踪 Plot Events
 -> _build_world_line
      组装世界线、语义摘要和世界情绪摘要
 -> _build_character_lines
      生成按人物组织的第二条线和连续情绪状态
 -> _build_knowledge_graph
      建立节点、证据边、聚合边及候选因果/别名边
 -> UTF-8 JSON
```

`SemanticEnricher` 在事件排序之后运行，因此读取的是统一的 World Event 序列；它在 Plot 聚合之前运行，因此仍能使用细粒度原文事件建立语义关系。

## 3. 代码模块

| 文件或目录 | 职责 |
|---|---|
| `pipeline.py` | 主编排、正文清理、分句、时间/实体/事件抽取、排序、别名、Plot 聚合、人物线和 KG |
| `semantics.py` | v5 语义候选层：事件帧、时间层、篇章共指、隐含情绪、ECPE、世界观断言 |
| `affect.py` | 显式情绪词、行为/生理线索、否定、强度、VAD、表达通道及句内原因 |
| `models.py` | `SourceSpan`、`TimeMention`、`EntityMention`、`EventItem`、`CharacterLineItem` |
| `tests/test_character_extraction.py` | 21 项单元与回归测试，包含中文编码防回归测试 |
| `audit_semantic_batch_v5.py` | 20 篇 v5 结果审计、语义字段计数、引用与 span 检查 |
| `semantic_batch_audit_v5.json` | 20 篇逐本及汇总审计数据 |
| `batch_results_en_v5/` | 10 篇英文小说的完整 JSON 结果 |
| `batch_results_zh_v5/` | 10 篇中文小说的完整 JSON 结果 |
| `SEMANTIC_V5_REPORT.md` | 本轮语义升级和实验结果的精简报告 |

## 4. 基础抽取算法

### 4.1 正文和原文偏移

`_book_body` 识别 Project Gutenberg 的 START/END 标志和尾部注释，只索引正文。顶层 `source.indexed_start/indexed_end` 记录正文在输入文本中的位置。所有实体和事件 span 均以原始输入文本为坐标系，而不是以清理后的正文为坐标系。

### 4.2 句切分

中英文句号、问号、感叹号、分号和换行均可形成边界。v5 修复了英文句号未从正文字符类排除的问题，避免多个英文句子被吞并为单个事件。每个句子保留：

- `sentence_index`；
- 清理后文本；
- 在原小说中的 `start/end`；
- 原始切分文本。

### 4.3 时间 mention 和基础排序

基础时间抽取覆盖：

- 章节序号；
- 绝对日期、年份和月份；
- “次日、后来、数年前”等相对时间；
- 早晨、夜晚、季节；
- 英文日期和相对时间表达。

`_order_events` 在约束明确时建立先后边并进行拓扑排序；证据不足时保留篇章顺序。基础排序结果不能等同于真实故事时间，v5 的 `temporal_context` 专门描述叙事层级和回忆关系。

### 4.4 人物与地点 mention

中文人物识别综合姓氏表、称谓上下文、jieba 词性、关系词和停用词；英文人物使用大写专名和角色上下文；地点使用中英文地点词表。每个 mention 包含：

```json
{
  "text": "王明",
  "entity_id": "C001",
  "entity_type": "character",
  "sentence_index": 12,
  "confidence": 0.83,
  "start": 248,
  "end": 250
}
```

低置信候选只写入 `indexes.character_candidates`，不会自动生成 Character Line。

### 4.5 World Event

句子满足以下任一条件时可生成 World Event：

- 包含中英文动作触发词；
- 包含需要保留的明确时间锚点；
- 包含显式或行为情绪证据。

v5 使用独立的 Unicode 中文触发词和姓氏 overlay，避免旧源码编码污染导致真实 UTF-8 中文无法召回。World Event 包含：

- `event_id`、`sequence`、`source_span`；
- `time`、`space`、`participants`；
- `event.raw_text`、`triggers`、`affect`；
- 待 Designer 填写的 `summary` 和 `narrative_function`；
- `world_state`、`source` 和篇章信息。

### 4.6 Plot Event 聚合

World Event 是细粒度证据单位，不天然等于完整情节事件。`_merge_plot_events` 根据以下条件聚合相邻或局部事件：

- 没有强时间边界；
- 共享人物或地点；
- 触发词和局部语境具有连续性；
- 位于允许的短篇章窗口内。

Plot Event 保留 `member_world_event_ids`、多个 `source_spans`、参与人物、地点、触发词和 `affective_context`。KG 为每个成员建立 `aggregates` 边，因此聚合不会删除原始 World Event。

该算法改善事件可追踪性和情节粒度，但仍不能仅凭规则完整判断复杂句中的所有谓词论元和叙事层级；v5 事件帧用于进一步标注嵌套结构。

## 5. v5 语义候选层

### 5.1 嵌套事件帧

`SemanticEnricher._event_frames` 为每个 World Event 建立 `event.semantic_frames`。

普通事件：

```json
{
  "frame_id": "E00001_F0",
  "layer": "current",
  "frame_type": "surface_event",
  "actors": ["C001"],
  "locations": ["L002"],
  "text": "王明走到桥边。",
  "confidence": 0.72,
  "epistemic_status": "explicit"
}
```

对于“王明想起多年前在桥边遇见她的那一天”，生成：

1. `mental_access`：当前叙事中的“想起”；
2. `recalled_event`：`embedded_memory` 层中的“遇见”；
3. `parent_frame_id`：从回忆事件指回心理访问帧；
4. `epistemic_status=reported_memory`：明确这是被叙述的记忆，不是当前事实。

当前实现覆盖显式回忆、回想、记得和梦见结构。回忆中的回忆、自由间接引语和同句多谓词的完整语义角色仍需更强模型复核。

### 5.2 叙事时间层

每个事件新增 `time.temporal_context`：

```json
{
  "layer_id": "T1",
  "depth": 1,
  "relation_to_previous": "FLASHBACK",
  "discourse_time_referent": "多年前",
  "reliability": "reported",
  "requires_review": false
}
```

`relation_to_previous` 取值：

| 值 | 含义 |
|---|---|
| `CONTINUES` | 延续当前叙事时间层 |
| `FLASHBACK` | 进入显式回忆层 |
| `RETURN_TO_PARENT` | 从回忆返回父时间层 |
| `COREFERENCE_TO_TIME_CONTEXT` | “那时、彼时”等需要解析到已有时间上下文 |

时间栈用于保留主线和回忆层关系；嵌套过深或时间指代没有可靠 referent 时设置 `requires_review=true`。该字段用于约束 Designer，不能直接被当作人工校验后的全局故事年表。

### 5.3 篇章共指候选

`_coreference` 为代词和指代短语维护最近五个人物 mention 的显著性窗口。候选分数综合：

- mention 距离和年龄衰减；
- 当前句明确人物；
- 最近说话者；
- 候选在窗口中的排名。

输出位于 `event.coreference`：

```json
{
  "mentions": [{
    "mention": "那个人",
    "offset": 8,
    "candidates": [
      {"entity_id": "C001", "surface": "王明", "score": 0.77},
      {"entity_id": "C002", "surface": "李宁", "score": 0.70}
    ],
    "resolved_entity_id": null,
    "requires_review": true
  }],
  "role_mentions": [],
  "speaker_candidate": "C001"
}
```

只有候选唯一，或第一候选与第二候选分差达到阈值时，才写入 `resolved_entity_id`。其他情况不会强行绑定人物，也不会据此直接修改 Character Line。

### 5.4 显式和隐含情绪

#### 显式情绪层

`AffectAnalyzer` 处理：

- 现代及部分古典中英文情绪词；
- 行为和生理线索；
- 否定词；
- 强度修饰；
- narration、dialogue、internal、action 通道；
- VAD：valence、arousal、dominance。

明确情绪词使用 `fill_mode=extract`；行为和生理线索使用 `fill_mode=infer`。情绪主体首先保留所有同句人物候选，只有距离证据明显时才给出最近主体候选。

#### v5 隐含情绪层

`_implicit_affect` 补充通过行动表达的情绪模式，例如：

- 折好或收起信件后不再打开：`avoidance_or_grief`；
- 默然、低头、不语：`suppressed_affect`；
- 强笑、冷笑：`masked_or_negative_affect`；
- 拂袖、摔杯、咬牙：`anger_or_resentment`；
- 长夜不寐、辗转反侧：`anxiety_or_grief`；
- 垂泪、哽咽：`grief`。

结果写入 `event.affect.implicit_candidates`。所有此类结果固定使用：

- `fill_mode=infer`；
- `requires_review=true`；
- 候选解释而非确定 emotion state；
- 原文 `source_span`；
- `holder_candidates` 和 VAD 候选。

因此 v5 的隐含情绪字段定义是 `emotion evidence + candidate interpretation`，不是人物真实感受的确定结论。

### 5.5 跨事件 Emotion-Cause Pair Extraction

v5 保留 v4 的局部原因候选，同时增加 `_ecpe`：对每个有情绪证据或隐含情绪候选的事件，向前检查最多八个事件。评分依据：

- 显式“因为、由于、得知、看到、because、after”等因果证据；
- 原因事件与情绪事件是否共享人物；
- 两个事件的篇章距离；
- 原因是否更可能只是背景条件。

输出关系：

| `relation_type` | 含义 | 是否默认复核 |
|---|---|---|
| `cause` | 存在显式因果触发证据 | 否，但仍保留置信度 |
| `candidate_cause` | 局部共享人物/邻近关系 | 是 |
| `background_condition` | 更远的背景条件候选 | 是 |

结果同时写入：

- `world_line.semantic_summary.ecpe_candidates`；
- 情绪事件的 `semantic_cross_event_cause_candidates`；
- KG 的 `semantic_possible_emotion_cause` 边。

该算法显式区分确定性等级，但仍不是经过人工 gold set 训练和评估的完整 ECPE 模型，不能可靠区分人物误判、叙述者解释、情绪对象和情绪后果。

### 5.6 别名、称谓和未命名角色

人物归一分四层：

1. `canonical_alias_groups`：仅接受显式等价证据；
2. `alias_candidates`：同姓、局部邻近、简称等候选；
3. `title_alias_candidates`：字、号、绰号、官职、亲属关系、尊称和身份称谓；
4. `unnamed_role_chains`：无法绑定实名的文档内角色链。

显式“又名、即、本名、原名、字、号、绰号”句式可以进入 canonical 审核流程。官职和亲属称谓不会仅凭相邻出现自动合并。该策略优先保证精度，代价是同一人物的 Character Line 可能暂时保持拆分，等待 Designer/LLM 或人工复核。

### 5.7 世界观断言

`_worldview` 从已保留的事件证据中抽取：

| 类别 | 内容示例 |
|---|---|
| `institution` | 朝廷、官府、学校、科举、宗族、家法、法律、军队 |
| `power` | 命令、服从、统治、权力、臣服、阶级 |
| `ritual` | 礼仪、婚礼、丧礼、祭祀、跪拜、焚香 |
| `religion` | 神佛、祠宇、寺庙、教堂、上帝 |
| `taboo` | 禁忌、不得、不可、犯讳 |
| `resource` | 银两、粮食、土地、财产、贡税、供养 |
| `value` | 孝道、节义、名节、体面、荣誉、廉耻、责任 |
| `symbol` | 象征、征兆、预兆、梦兆、天兆 |

每条 `worldview_assertion` 包含 `assertion_id`、`category`、`evidence_terms`、`event_id`、原句、`fill_mode=extract`、`confidence` 和 `requires_llm_interpretation`。symbol 和 value 等开放解释默认交给 LLM 复核。

关键词命中只是世界观证据，不等同于完整的制度规则或价值系统。Designer 需要结合多个断言、相关事件和原文上下文生成世界规则。

## 6. JSON 生成物结构

### 6.1 顶层结构

| 字段 | 内容 |
|---|---|
| `schema_version` | 当前为 `nlp-index-0.1` |
| `source` | 输入标识、原文字符数、正文索引范围 |
| `world_profile` | 地点和待 LLM 补全的世界摘要字段 |
| `world_line` | World Events、Plot Events、情绪摘要和语义摘要 |
| `character_profiles` | 确认人物及其出现统计 |
| `character_resolution` | canonical/候选别名、称谓候选、未命名角色链 |
| `character_lines` | 每个人物的事件序列和情绪状态转移 |
| `knowledge_graph` | nodes 与 edges |
| `indexes` | 时间、实体、人物候选、事件数和未解析代词数 |
| `handoff` | Designer/LLM 必填字段和证据政策 |

### 6.2 `world_line`

```text
world_line
 ├─ events[]
 │   ├─ event_id / sequence / source_span
 │   ├─ time.temporal_context
 │   ├─ event.semantic_frames
 │   ├─ event.coreference
 │   ├─ event.affect
 │   └─ participants / space / world_state
 ├─ plot_events[]
 │   ├─ plot_event_id
 │   ├─ member_world_event_ids
 │   ├─ source_spans
 │   └─ affective_context
 ├─ affective_summary
 └─ semantic_summary
     ├─ ecpe_candidates
     └─ worldview_assertions
```

### 6.3 Character Line

每个 Character Line item 包含：

- `character_id`、`sequence`、`world_event_id`；
- `role`、`source_span`、`action`、`perception`；
- `psychology.affect.before/during/after/delta`；
- `transition_type`；
- `relationships` 和 `source`。

状态连续性要求同一人物上一项的 `after` 等于下一项的 `before`。只有确认人物会自动建立 Character Line；未解决共指不会强行加入。

### 6.4 Knowledge Graph

主要节点：

- `character`、`location` 等实体节点；
- `event`；
- `plot_event`；
- `unnamed_character_role`。

主要边：

- `participates`：事件到参与人物；
- `aggregates`：Plot Event 到 World Event；
- `possible_alias`：未确认人物别名；
- `mentions_unnamed_role`：事件到未命名角色；
- `possible_emotion_cause`：v4 局部原因候选；
- `semantic_possible_emotion_cause`：v5 带类型的 ECPE 候选。

所有 KG 边必须引用已存在节点；候选边保留 `epistemic_status=candidate`、置信度和证据。

## 7. Designer 和 Controller 交接

### 7.1 Designer 的读取顺序

1. 读取 `world_profile` 和 `world_line.semantic_summary.worldview_assertions` 建立世界背景候选；
2. 读取 `world_line.plot_events` 获得情节级骨架；
3. 通过 `member_world_event_ids` 回查细粒度 World Event 和原文 span；
4. 读取 Character Lines 与 `event.coreference`，复核人物归属；
5. 读取显式情绪、隐含情绪和 ECPE 候选；
6. 对 `requires_review=true` 的内容结合原小说上下文进行 LLM 判断；
7. 再进行互动游戏和心理测量适配。

### 7.2 Designer 必须补全的字段

`handoff.llm_required_fields` 当前包含：

- `event.summary`；
- `event.narrative_function`；
- `event.causes`；
- `character.motivation`；
- `character.emotion`；
- `character.relationship_changes`；
- `adaptation.bridge_content`。

LLM 填写任何新字段时必须同时提供：

- 引用的 `event_id`；
- 对应 `source_span`；
- `fill_mode=extract|summarize|infer|adapt|unresolved`；
- 置信度；
- 与原文冲突时的处理说明。

### 7.3 Controller 使用约束

Controller 可以直接使用明确事件、确认人物、原文 span 和 Plot 聚合关系作为剧情树证据。以下内容不能直接当作确定剧情边：

- `candidate`；
- `infer`；
- `possible_*`；
- `requires_review=true`；
- 没有原文证据的 LLM 补全。

心理测量点仍应由 Designer 完成小说语义和问卷维度适配后交给 Controller，不能由 NLP 关键词直接判定。

## 8. 20 篇真实实验

### 8.1 实验输入与方法

- 10 篇英文小说；
- 10 篇中文小说；
- 每篇读取完整原文，不截断、不抽样；
- 每篇重新执行完整 `NovelIndexer`；
- 中文事件触发编码修复后，20 篇全部从头重跑；
- `audit_semantic_batch_v5.py` 读取原文和结果 JSON 重新计算指标；
- 汇总不是手工填写。

审计检查：

- World Event 与 Plot Event 数量；
- Plot 聚合减少量；
- 事件帧和嵌套帧；
- Flashback 和时间复核标记；
- 共指候选、自动解决和待复核数量；
- 隐含情绪候选；
- ECPE 及显式原因数量；
- 世界观断言；
- 称谓与 canonical alias；
- 所有事件引用是否存在；
- 情绪证据 span 是否与原文一致。

### 8.2 v4 与 v5 对比

| 指标 | v4 | v5 |
|---|---:|---:|
| World Events | 126,216 | 130,125 |
| Plot Events | 109,884 | 115,879 |
| Plot 聚合减少量 | 16,332 | 14,246 |
| 嵌套回忆帧 | 无该字段 | 844 |
| 明确 Flashback | 无该字段 | 11 |
| 时间复核事件 | 无该字段 | 322 |
| 共指 mention | 无统一审计 | 53,073 |
| 自动解决共指 | 无统一审计 | 5,261 |
| 需复核共指 | 无统一审计 | 47,812 |
| 隐含情绪候选 | 无独立字段 | 399 |
| 扩展 ECPE 候选 | 1,452 个旧局部候选 | 2,394 |
| 其中显式因果 ECPE | 无独立分类 | 944 |
| 世界观断言 | 无该字段 | 3,378 |
| 称谓别名候选 | 无独立审计 | 2,038 |
| canonical alias groups | 未作为本轮指标 | 0 |
| 错误事件引用 | 0 | 0 |
| 证据 span 错误 | 0 | 0 |

v4 和 v5 的 Plot 数量不能单独解释为语义质量升降。v5 修复了中文事件召回，因此 World Event 基数增加；事件聚合质量需要人工标注的 Plot Event gold set 才能评价 precision、recall 和边界一致性。

`canonical_alias_groups=0` 不表示小说中没有别名，只表示本批次没有关系达到当前“显式等价证据才自动归一”的高精度门槛。2,038 条称谓候选若被直接合并，会产生不可接受的人物串线风险。

### 8.3 测试结果

当前 21 项测试全部通过，覆盖：

- 中文和繁体人物候选；
- Gutenberg 正文偏移；
- 候选人物不生成 Character Line；
- Plot 聚合可追踪性；
- 未命名角色和别名精度策略；
- 情绪证据 span、否定和人物状态连续性；
- 英文句号切分；
- 英文和中文嵌套回忆帧；
- Flashback 时间层；
- 英文和中文世界观证据；
- 显式 ECPE；
- 中文隐含情绪必须保持 infer candidate；
- 中文编码污染防回归。

当前实验没有人工 gold set，因此这些测试证明的是软件行为、字段完整性和证据一致性，不证明文学语义 precision/recall 已达到研究目标。

## 9. 七类问题的当前状态

| 原问题 | v5 已完成 | 仍需 LLM/模型或人工解决 |
|---|---|---|
| 触发词不等于 Plot Event | World/Plot 分层、成员追踪、显式回忆事件帧 | 任意谓词论元、复杂嵌套和情节边界 gold evaluation |
| 时间不是完整推理 | 时间层、回忆栈、返回父层、指代复核 | 不可靠叙述、多视角同一事件、深层插叙和全局时间约束求解 |
| 人物绑定不是共指 | 篇章显著性候选、说话者候选、自动解决阈值 | 文学共指、自由间接引语、省略主语和唯一实体判定 |
| 情绪偏证据匹配 | 显式/行为/隐含候选分层、VAD、主体候选 | 反话、典故、礼制语境和人物真实感受 |
| 情绪原因不是完整 ECPE | 八事件窗口、原因/候选/背景分类、KG 边 | 情绪对象、结果、人物误判、叙述者解释和跨段因果 |
| 别名精度与完整性冲突 | canonical、一般候选、称谓候选、未命名角色四层分离 | 跨章节身份归一及高召回 canonical resolution |
| 世界观不是完整 KG | 八类证据断言、事件锚点和 LLM 解释标记 | 从证据归纳完整制度、权力结构和世界运行规则 |

## 10. 已知边界与研究结论

v5 已把七类问题从“缺少明确结构”推进到“有来源、有候选类型、有置信度、有复核边界”的状态。它更适合成为 NLP-only 基线，以及 NLP+LLM 实验中的确定性前置层。

但以下结论不能从当前实验推出：

- 不能声称纯 NLP 已完整理解小说；
- 不能声称 53,073 个共指 mention 均已正确绑定；
- 不能把 2,394 个 ECPE 候选都当成真实原因；
- 不能把 3,378 条世界观证据直接等同于完整世界规则；
- 不能声称 Plot Event 边界达到人工编辑水平；
- 不能声称这些字段已经具备心理测评效度。

下一阶段需要建立人工标注 gold set，至少标注事件边界、时间关系、人物共指、隐含情绪、ECPE、别名和世界观断言，再分别计算 precision、recall、F1、校准误差和跨小说鲁棒性。NLP+LLM 组应在相同原小说、问卷、输出 schema 和评测集上，仅增加对候选字段的有证据复核与游戏/心理测量适配。

## 11. 运行命令

单元测试：

```powershell
$env:TEMP = "C:\Windows\Temp"
$env:TMP = "C:\Windows\Temp"
python -m unittest discover -s narrative_nlp\tests -v
```

处理单篇小说：

```powershell
python -m narrative_nlp.pipeline `
  C:\path\to\novel.txt `
  --output C:\path\to\result.json `
  --source-id novel-001
```

重新审计 v5 的 20 篇结果：

```powershell
python narrative_nlp\audit_semantic_batch_v5.py
```

审计输出：

```text
narrative_nlp/semantic_batch_audit_v5.json
```
