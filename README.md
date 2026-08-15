# Because of YOU v3: Narrative Data Pipeline

当前数据流：

```text
原小说 + 原心理量表
→ narrative_nlp v5 双索引知识图谱
→ Designer Agent v5 语义修正、补全及有限改编
→ 优化后的双索引知识图谱
→ Controller 内部规划状态树（propose → evaluate → beam select）
→ 根节点生成开场白；后续节点生成题干；边生成选项
→ Controller 记录交互并在终局后准备 Critic 输入
```

## 模块

| 路径 | 职责 |
|---|---|
| `narrative_nlp/` | v5 NLP 算法、测试、实验结果和说明 |
| `backend/designer.py` | Designer Agent v5，输出优化后的双索引图谱 |
| `backend/designer_input.py` | 小说、NLP 图谱和量表的证据适配与校验 |
| `backend/measurement_model.py` | 测量维度、题项、行为机会、覆盖率与效度约束的结构化和校验 |
| `backend/model_gateway.py` | DeepSeek/OpenAI-compatible JSON 调用 |
| `prompts/designer.yaml` | Designer v5 系统提示词 |
| `plot_tree/` | Controller 内部复用的状态树结构搜索、状态增量和校验实现 |
| `controller/` | 状态树规划、开场、逐轮题干/选项、自由输入、数据库和 Critic 门控 |
| `prompts/controller.yaml` | Controller 统一的规划与运行时提示词 |
| `tools/run_source_designer.py` | 小说到 Designer 优化图谱的命令行入口 |
| `pipeline.json` | 三种实验条件的统一配置阀门 |
| `pipeline/` | 条件路由、统一溯源和共享建树编排 |
| `tools/run_pipeline.py` | 从实验条件选择一直运行到情节树的统一入口 |

## 运行

统一运行入口（推荐）：

```powershell
python tools\run_pipeline.py --config pipeline.json
```

`pipeline.json` 中唯一的技术方案阀门是：

```json
{"condition": "nlp_agent"}
```

可选值为 `nlp_agent`、`nlp_only`、`agent_only`。也可以临时覆盖而不修改文件：

```powershell
python tools\run_pipeline.py --config pipeline.json --condition nlp_only
```

三种条件生成的 `graph.json` 都会写入相同的 `pipeline_provenance`，再进入 Controller 内部的状态树规划器。原独立 `plot_tree` 代码只保留为内部结构搜索实现，不再作为独立 Agent；Controller 负责开场白、每轮题干、选项和自由输入解释。

每次运行还会创建 `game.sqlite3`，实时记录 session、round、options、response time、hesitation、free text、state snapshots、measurement observations 和 model calls。只有 session 进入 `finished` 后，Controller 才能创建 `critic_jobs` 输入。

先生成 Designer 优化图谱：

```powershell
python tools\run_source_designer.py C:\path\novel.txt `
  --nlp-index C:\path\nlp-v5.json `
  --questionnaire game_design\questionnaires\mssmhs.json `
  --output C:\path\optimized-dual-index.json
```

生产路径必须启用真实模型。测试中的 `ScriptedGateway` 只验证结构和数据流，不提供生产选项。

## 测量模型

Designer 优化图谱包含独立的 `measurement_model`：

- `dimensions`：原量表维度与原题 ID、构念定义、行为指标、适用情境、排除条件和污染风险。
- `opportunities`：引用真实剧情事件和人物的测量机会，不包含最终题干或玩家选项。
- `coverage_plan`：全部原题的已映射、未映射清单，各维度机会数及完整覆盖状态。
- `validity_constraints`：社会赞许、阅读负荷、游戏技能、剧情熟悉、后果透明和重复暴露约束。
- `runtime_contract`：Designer、Controller 状态树规划和 Controller 逐轮实现的职责边界。

未映射题项保留在 `coverage_plan.unmapped_item_ids` 中供审计，系统不会为了覆盖率强行扭曲原作。Controller 只能从当前状态可用的 opportunity 中进行运行时语义判定。

## 测试

```powershell
python -m unittest discover -s narrative_nlp\tests -v
python -m unittest discover -s backend\tests -v
```
