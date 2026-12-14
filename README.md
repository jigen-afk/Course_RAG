# 数据结构课程答疑机器人

本机演示系统，Python + Streamlit + 本地 BGE + FAISS + DeepSeek。提供真实引用、原文分区预览、拒答和可复现实验。

## 启动与日常使用

macOS / Linux 在仓库目录运行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env  # 仅首次配置；已有文件请保留
python rag.py build --size 384
python -m streamlit run app.py
```

在 `.env` 中填入 `DEEPSEEK_API_KEY` 后再运行问答；建库和检索无需 API 密钥。Windows 可运行 `./start.ps1`，已有 `.env` 会保留不覆盖。

Embedding 默认使用免费的本地 `BAAI/bge-small-zh-v1.5`，首次建库下载模型，不需要 embedding API。如已下载到 `data/model`，设置 `EMBEDDING_MODEL_PATH=data/model`、`EMBEDDING_DEVICE=cpu`。DeepSeek 配置为 `DEEPSEEK_API_KEY`、`DEEPSEEK_BASE_URL`、`DEEPSEEK_MODEL`。密钥只留在 `.env`，不进入报告或代码。资料、索引和本地模型的相对路径均相对仓库根目录解析。更改配置后重启应用。

`.env.example` 默认关闭 SDK 自动重试和格式修复（`MAX_RETRIES=0`、`ANSWER_REPAIR_ATTEMPTS=0`），每次输出最多 `MAX_OUTPUT_TOKENS=768`。需要更长回答或一次格式修复时可显式调整；格式错误、截断响应与修复调用的实际 token 都会累计。

「图表读取」支持自动、始终读取、仅文字三种方式。自动模式在竖式、填空、表格、数字例题等问题中，将最相关的一个 PDF 分区原图与文字一并送入回答请求；始终读取默认最多两个分区。可以用 `VISION_MODE`、`VISION_MAX_REGIONS`（1–3）、`VISION_MAX_SIDE`（640–1600）配置，默认最长边约 1200 像素。原图与证据 ID 绑定，引用仍由后端校验；结果会显示实际读取的原图数量。图像输入使用现有 DeepSeek Flash 和同一个密钥，接口见 [官方 Vision 文档](https://api-docs.deepseek.com/guides/vision/)。

这能读取原生文字抽取漏掉的竖式数字、表格单元格、下划线旁答案和上下标。它按需读取已检索到的原图，不在建库时对所有页面逐页 OCR；图片中的文字尚不自动进入 embedding 索引。普通文字题不额外发送图片，开启原图会增加输入 token。对没有提供具体图的题目，不能拿讲义例图替代作答。

答疑页输入完整问题。每段结论后的 [1] 等编号对应“答案引用”，显示章节、PDF 页码和原始幻灯片分区；“全部检索候选”仅供分析。历史问答不加入下一次检索或生成上下文。支持清空记录。

## 资料与索引

`resource` 有 9 份 PDF，共 234 页。当前版面规则限定为横向单幻灯片和纵向 2×3 六宫格，新增不同版式需先验证解析。按 token 上限切分，重叠 32，不跨幻灯片；原始代码换行保留。精确去重保留全部出处；无法可靠还原的图片关系和公式不推测。低文字量页面记录于 `data/extraction.json`。

`python rag.py extract` 只解析；`python rag.py build --size 384` 建库；`python rag.py search --question "什么是稳定排序？"` 检索。检索默认前 5 条。切分不得超过 480 token，避免超过模型长度；单个问题限制 4000 字符。

报告生成时会把仅依据开发集选出的索引复制到 `data/index`，并保存 `calibration.json`。界面仅在切分长度和语料指纹一致时使用该阈值；否则使用 `.env` 的 `MIN_SIMILARITY`。阈值不是置信度；修改语料后重建并重新评估。程序检测原始 PDF 指纹或模型路径变化并要求重建。

相似度阈值用于判断整题是否进入生成：最高分不足时直接拒答，不调用 API；通过后保留全部 top-k 证据。此前逐条过滤证据会丢掉排名较低、但包含定义的片段；原报告的开发集 q09 正是这种情况。

## 模块与轻量基准

`rag.py` 保留原有 CLI 和调用接口；实现拆到 `course_rag/config.py`（配置）、`documents.py`（解析与切分）、`embeddings.py`（本地模型缓存）、`retrieval.py`（FAISS）和 `generation.py`（证据选择、引用校验和生成）。实验显式指定索引目录，不再修改全局索引路径；断点缓存区分生成预算与流水线版本。

建库后会进一步合并文字完全相同的片段，并保留所有原始出处；代码内部空白不参与近似归一化。应用加载拒答阈值时会同时核对模型、语料、切分、重叠、top-k 和流水线版本，避免更改检索数量后误用旧阈值。

```bash
python -m pytest -q
python benchmark.py --label offline
python benchmark.py --label smoke --live-limit 2
```

默认基准只跑 20 道开发集题的本地检索，API 调用为零。显式指定 `--live-limit` 才会进行在线冒烟测试；上限为 3 次请求（包含格式修复尝试），默认每次最多 384 输出 token，证据共最多 1200 字符，不调用评分模型。在线用例为原报告中的 q09 和一个应拒答题，阈值沿用报告的 384-token 配置 0.55；这是定向回归检查，不是完整准确率评测。输出保存在 `data/benchmarks/<label>.json`，包含语料/题集哈希、逐题命中、证据覆盖、耗时、状态和实际 token。

## 真实实验与评分

课程报告的 benchmark 设计、主实验与消融方案、论文式图表和完整图注见 [course_report/README.md](course_report/README.md)。该目录的绘图与核验脚本只读取已有日志，不调用 API；新 v2 题集明确标记为待标注、待实验。

`evaluation.jsonl` 是 60 道已由助理对照资料核验的题集，40 道可回答、20 道应拒答。开发集 20 题（12/8），测试集 40 题（28/12）。参考答案并非教师人工标注，`review_method` 如实记录为助理核验。`evaluation_draft.jsonl` 保留早期候选题，仅供追溯，不用于正式实验。

运行：

```powershell
python evaluate.py
python report.py
python -m pytest -q
```

实验比较 128 与 384 token，固定 top-k=5、overlap=32、模型、语料、题集和 Prompt。只在开发集对 top-1 分数以 0.01 步长搜索拒答阈值，最大化回答/拒答宏 F1，平分取较低阈值；两组独立校准。测试标签不参与阈值或配置选择。

较完整的评测可运行 `MAX_OUTPUT_TOKENS=1024 ANSWER_REPAIR_ATTEMPTS=0 MAX_RETRIES=0 python evaluate.py --workers 3`，再运行 `python report.py`。评分失败后只重试评分，生成失败后只补该题；历史已付费用量会累计，首次失败状态保留。报告导出 `benchmarks/full/summary.json` 和逐题 `results.jsonl`，不包含密钥。最新完整测试与配置说明见 [benchmarks/full/README.md](benchmarks/full/README.md)。

已有完整评测记录对应图像读取加入前的版本；该 60 题集未覆盖本次竖式图片案例，不能据其答案分数宣称图像识别准确率。新增的原图专项对照见 [benchmarks/vision/README.md](benchmarks/vision/README.md)。重新运行完整评测时，评分器也会接收答案所引的原图，图像配置纳入断点缓存身份。

输出 `REPORT.html`、`data/evaluation_128.json`、`data/evaluation_384.json`。断点结果在 `data/experiments`，相同配置成功项复用，服务或评分失败项重试。运行配置记录题集/语料哈希。重跑会实际调用 API 并产生费用，最多 4 个并发请求。

指标定义：

- 分区 Recall@5：标准证据分区在前五条候选中的覆盖率，按别名来源匹配；不等同于完整语义召回。
- 模型辅助答案准确率：测试集可回答题中，辅助评审认定覆盖关键点且无实质错误的比例；误拒答和服务错误计错，评分请求失败单独列出分母。
- 引用 ID 有效率：程序验证引用属于检索证据。引用语义支持率由模型辅助评审计算，二者分开。
- 正确拒答率：应拒答题中的拒答比例；误拒答率：可回答题中的拒答比例。服务错误不算拒答。
- 生成耗时和 token：记录真实请求；另列评分 token、合计 token 和请求次数，包含失败项及断点重试的已知用量。

自动辅助评审与生成使用同一模型，存在共同偏差，不能宣传为人工准确率。`human_review.csv` 提供独立人工评分栏目。填写 `human_correct`、`human_citation_supported`（0/1）、`reviewer` 后运行 `python import_review.py`，得到独立人工汇总，不覆盖自动成绩。再次生成报告会保留同一运行的人工栏目。

## 边界与异常

证据不足、缺图、缺少具体题目条件时说明原因。仅依据课程材料及明确标记的简单推导回答；不联网补充。API 鉴权、限流、连接、超时与引用格式失败分开提示，失败请求不伪装为资料缺失。

模型返回逐段 claims 和引用 ID，后端验证每段均有有效 ID，再由程序生成引用编号、章节和 PDF 页码。格式不合法最多修复一次。ID 有效不保证语义成立，因此保留原文供核验。

`REPORT.html` 包含至少 3 个真实错误/拒答案例。实验为小规模项目演示，复杂图题、多页算法和抽取损坏仍是边界；测试集不应反复用于调参。
