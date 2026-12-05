# 数据结构课程答疑机器人

本机演示系统，Python + Streamlit + 本地 BGE + FAISS + DeepSeek。提供真实引用、原文分区预览、拒答和可复现实验。

## 启动与日常使用

在 `D:\code\RAG` 运行 `./start.ps1`。首次建立虚拟环境并安装锁定版本。已有 `.env` 保留不覆盖。也可运行 `.\.venv\Scripts\python -m streamlit run app.py`。

模型已放在 `data/model`；`.env` 设置 `EMBEDDING_MODEL_PATH=data/model`、`EMBEDDING_DEVICE=cpu`。DeepSeek 配置为 `DEEPSEEK_API_KEY`、`DEEPSEEK_BASE_URL`、`DEEPSEEK_MODEL`。密钥只留在 `.env`，不进入报告或代码。更改配置后重启应用。

答疑页输入完整问题。每段结论后的 [1] 等编号对应“答案引用”，显示章节、PDF 页码和原始幻灯片分区；“全部检索候选”仅供分析。历史问答不加入下一次检索或生成上下文。支持清空记录。

## 资料与索引

`resource` 有 9 份 PDF，共 234 页。当前版面规则限定为横向单幻灯片和纵向 2×3 六宫格，新增不同版式需先验证解析。按 token 上限切分，重叠 32，不跨幻灯片；原始代码换行保留。精确去重保留全部出处；无法可靠还原的图片关系和公式不推测。低文字量页面记录于 `data/extraction.json`。

`python rag.py extract` 只解析；`python rag.py build --size 384` 建库；`python rag.py search --question "什么是稳定排序？"` 检索。检索默认前 5 条。切分不得超过 480 token，避免超过模型长度；单个问题限制 4000 字符。

报告生成时会把仅依据开发集选出的索引复制到 `data/index`，并保存 `calibration.json`。界面仅在切分长度和语料指纹一致时使用该阈值；否则使用 `.env` 的 `MIN_SIMILARITY`。阈值不是置信度；修改语料后重建并重新评估。程序检测原始 PDF 指纹或模型路径变化并要求重建。

## 真实实验与评分

`evaluation.jsonl` 是 60 道已由助理对照资料核验的题集，40 道可回答、20 道应拒答。开发集 20 题（12/8），测试集 40 题（28/12）。参考答案并非教师人工标注，`review_method` 如实记录为助理核验。`evaluation_draft.jsonl` 保留早期候选题，仅供追溯，不用于正式实验。

运行：

```powershell
python evaluate.py
python report.py
python -m pytest -q
```

实验比较 128 与 384 token，固定 top-k=5、overlap=32、模型、语料、题集和 Prompt。只在开发集对 top-1 分数以 0.01 步长搜索拒答阈值，最大化回答/拒答宏 F1，平分取较低阈值；两组独立校准。测试标签不参与阈值或配置选择。

输出 `REPORT.html`、`data/evaluation_128.json`、`data/evaluation_384.json`。断点结果在 `data/experiments`，相同配置成功项复用，服务或评分失败项重试。运行配置记录题集/语料哈希。重跑会实际调用 API 并产生费用，最多 4 个并发请求。

指标定义：

- 分区 Recall@5：标准证据分区在前五条候选中的覆盖率，按别名来源匹配；不等同于完整语义召回。
- 模型辅助答案准确率：测试集可回答题中，辅助评审认定覆盖关键点且无实质错误的比例；误拒答和服务错误计错，评分请求失败单独列出分母。
- 引用 ID 有效率：程序验证引用属于检索证据。引用语义支持率由模型辅助评审计算，二者分开。
- 正确拒答率：应拒答题中的拒答比例；误拒答率：可回答题中的拒答比例。服务错误不算拒答。
- 生成耗时和 token：记录真实请求；不含辅助评分调用消耗。

自动辅助评审与生成使用同一模型，存在共同偏差，不能宣传为人工准确率。`human_review.csv` 提供独立人工评分栏目。填写 `human_correct`、`human_citation_supported`（0/1）、`reviewer` 后运行 `python import_review.py`，得到独立人工汇总，不覆盖自动成绩。再次生成报告会保留同一运行的人工栏目。

## 边界与异常

证据不足、缺图、缺少具体题目条件时说明原因。仅依据课程材料及明确标记的简单推导回答；不联网补充。API 鉴权、限流、连接、超时与引用格式失败分开提示，失败请求不伪装为资料缺失。

模型返回逐段 claims 和引用 ID，后端验证每段均有有效 ID，再由程序生成引用编号、章节和 PDF 页码。格式不合法最多修复一次。ID 有效不保证语义成立，因此保留原文供核验。

`REPORT.html` 包含至少 3 个真实错误/拒答案例。实验为小规模项目演示，复杂图题、多页算法和抽取损坏仍是边界；测试集不应反复用于调参。
