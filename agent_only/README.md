# Agent-only condition

该实验组不读取 `narrative_nlp` 产物，不使用 NLP-only 对齐器；Agent-only Designer 直接读取原小说和原心理量表，生成与其他组相同 Schema 的：

```text
world_line + character_lines + knowledge_graph + measurement_model
```

它仍然必须为事件、人物和测量机会提供原文字符区间和稳定 ID。后续使用与其他实验组相同的 Controller；Controller 内部先规划状态树，再实现每一轮内容。这样三组只在“图谱/测量机会的生成方式”上不同。

运行：

```powershell
python -m agent_only.run novel.txt game_design\questionnaires\mssmhs.json agent-only-graph.json
```
