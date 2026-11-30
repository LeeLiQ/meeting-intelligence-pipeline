# BACKLOG — Line B（pull 式）

> 规则：每项 ≤30 min、独立可完成、有验收。有精力就取一个：对 Claude 说 **"取 B\<N\>"**。
> 做完打勾并在条目下写一行收获。Claude 负责补充新条目，保持待取项 ≥3 个。

> **2026-09-07 重排**（依转型 project 回函）：旧 pipeline 已归档到 `_archive/pipeline-v1/`；Whisper 已抄成
> `coachagent/transcribe.py`，B2 因此取消；**下一条直取 B3**。节奏 checkpoint（非日程）：约每周 1 条，10 月底到 B6。

- [x] **B1 — 从零搭包**：在 repo root 直接建 `coachagent/` 包（**不跑 `uv init`**——root 已是 uv project），
  写一个能跑的 hello-LLM 脚本（从 `.env` 读 key）。
  - 目的：现代 Python 工程起步（uv、pyproject、包布局）。
  - 验收：`uv run python -m coachagent.hello` 打印一条模型回复。
  - 概念：uv workflow / src layout。参考：`helper/llm/` 的 provider 接口（看思路，不复用代码）。
  - 注意：`uv init` 在 root 会直接报错拒绝（pyproject 已存在）；`uv init coachagent` 则会把 root 的
    pyproject 改成 `[tool.uv.workspace]` 并生成第二个 pyproject —— 两者都不要。pydantic 与
    python-dotenv root pyproject 里已有，B1 无需 `uv add`。

- [x] ~~**B2 — transcribe CLI**~~ 取消（2026-09-07）：Whisper 无 agent 学习价值，直接由 Claude 从 v1 抄成
  `coachagent/transcribe.py`。用法：`uv run python -m coachagent.transcribe <audio> [-o out.md] [--model base]`。
  首次对真实录音跑通时顺手验证，不单独占一条。

- [x] **B-MVP — workflow 端到端**（2026-10-11 插入，2026-10-18 完成；协作模式：双方出骨架 → 对比 → Qian 亲手写）：
  mp4 → ffmpeg → Whisper → 一次 AI 清理 → 终端问答。骨架见 `outputs/skeleton/r2/`（写代码顺序在其 README §5）。
  - 验收：`uv run python -m coachagent.cli <mp4>` 产出 `cleaned.md`，并回答"有几个不同的人"（附依据）。✅
  - 概念：Protocol vs ABC、依赖注入/Composition Root、Pydantic v2 models、用户级 config/credential store。
  - 收获（Claude 草拟，Qian 可改写）：Python 没有编译期，"编译器"要自己拼（ruff + pyright + import-linter + smoke test）；
    异常只在跨抽象边界时转换，回滚用 bare `raise`；import 走 `sys.path`，启动方式决定能不能找到模块。
  - 遗留：auth.json 写回分支未实测（`.vscode` 设好 `useEnvFile: false` 后可测）；adapter 层 temperature 兼容未做（当前模型不支持，全链路不传）。

- [ ] **B-MVP+ — 收尾小项**（可选，各 ≤10 min）：
  - `.gitignore` 加 `_scratch/`（备份文件目前被 git 追踪）
  - 删除遗留 `coachagent/hello.py`、`transcribe.py`、`model_providers/client.py`，并从 `[tool.pyright]`/`[tool.ruff]` exclude 中移除
  - 复制 `_scratch/vscode/*.json` → `.vscode/`

- [ ] **B3 — 第一次 tool call**（2026-10-11 改）：给问答加 `search_transcript` / `read_transcript_window` 两个 tool
  （骨架 `outputs/skeleton/r2/coachagent/tools/`），让模型返回 tool-call 请求，打印其 args。
  原 `extract_meeting_notes` 并入 B5（它本质是借 tool call 做结构化抽取，和 structured output 重叠）。
  - 目的：tool/function calling 解剖——只到"模型提议调用"，不执行。
  - 验收：能用自己的话说清 tool schema 的三要素，以及模型*何时决定*调用。
  - 概念：tool calling vs structured output（v2 的 confusion pair #1/#3）。对照物：
    `_archive/pipeline-v1/helper/pipeline/stages.py:407` 的 `response_format=` 就是 structured output——B3 做的是另一件事。
  - SDK 注意：用 `client.responses.create(..., tools=[...])`，不用 `chat.completions`（B1 已撞过废弃）。

- [ ] **B4 — 最小 agent loop**：执行 tool → 结果喂回 → final answer 或 `max_steps` 停。
  - 目的：agent loop + **stop conditions**（v2 记录的头号薄弱点）。
  - 验收：能指出所选 stop condition 防住哪个失败模式（如无限 tool 调用）。

- [ ] **B5 — Schema 化模板**：把会议模板定义成 Pydantic schema，agent 从 transcript 填出合法实例并渲染成 `agent.md`。
  - 目的：schema 驱动抽取；模板与代码同源，模板升版即 schema 升版。
  - 验收：对一段 transcript 产出通过校验的实例。
  - 概念：structured output / Pydantic v2。

- [ ] **B6 — diff 批改器**：对比 `mine.md` 与 `agent.md`，产出"漏项 / 误解 / 结构差异"报告。
  - 目的：闭合 Line A 循环——从此批改自动化。
  - 验收：对一次真实 session 跑出 `diff.md`，且我认可其中至少一条批改。

**后备（B6 之后再展开）：** B7 RAG over `coach/sessions/`（embedding、vector store、chunking）
→ B8 error-pattern memory（跨 session 记住我的薄弱点，针对性出题）→ B9 eval + tracing。
