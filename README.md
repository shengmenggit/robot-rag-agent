# 扫地机器人说明书问答 Agent

基于两款扫地机器人的官方说明书，实现中文售后问答、连续追问、证据引用与资料不足拒答。项目重点是将检索、工具调用、会话存储和错误分析连接成一个可演示的应用。

> 本版已归档应用源码、109个知识块、评测题集和开发环境依赖记录。功能在开发者Windows电脑上运行验证；发布整理时完成语法、数据重建与历史指标复核，尚未在全新机器重跑模型和数据库链路。

## 目录入口

| 入口 | 内容 |
| --- | --- |
| [robot_rag_agent/](robot_rag_agent/) | 完整工程：源码、网页、数据、依赖和配置样例 |
| [docs/](docs/) | 架构、评测、演示及发布核对 |

运行命令均在`robot_rag_agent/`工程目录内执行。工程内部相对路径保持一致，源码内容未因目录整理而修改。

## 功能

- 两份官方说明书，109个知识块：S8为57个，Q5 Pro为52个。
- 根据产品型号过滤候选资料，统一处理型号输入大小写。
- 多语言向量检索与BM25关键词检索，通过RRF融合并使用重排模型筛选。
- 结合会话历史补全省略问题，并生成英文检索关键词。
- Agent通过`search_manual`工具获取说明书证据，工具绑定当前型号。
- 回答附知识编号、说明书文件、PDF页码和官方来源；信息不完整时澄清，证据不足时拒答。
- 使用MySQL保存会话、问答及引用，网页支持会话历史。
- FastAPI接口、网页交互与SSE处理进度展示。

## 技术与模型

| 部分 | 使用方案 |
| --- | --- |
| 接口与交互 | Python、FastAPI、网页、SSE |
| Agent | LangChain、LangGraph、DeepSeek模型接口 |
| 向量库 | Chroma，cosine距离 |
| 向量模型 | intfloat/multilingual-e5-small，CPU运行 |
| 关键词检索 | rank-bm25 |
| 融合 | RRF，按排名融合 |
| 重排 | BAAI/bge-reranker-base，CPU运行 |
| 会话存储 | MySQL |

SSE展示处理阶段，当前没有逐字输出答案。项目没有训练上述向量模型或重排模型。

## 检索与回答

`问题与型号 → 历史理解/查询改写 → Agent调用检索工具 → 型号过滤与双路召回 → RRF融合 → 重排 → 证据回答与引用编号校验 → MySQL保存 → 返回网页`

当前每路召回8条、融合后保留8条进入重排，通常将重排后的3条提供给回答模型。Agent可根据证据不足调整查询，最多检索3次。

详细模块关系见[架构说明](docs/ARCHITECTURE.md)，脚本分类见[文件与复现说明](docs/FILE_GUIDE.md)。

## 主要实验

80条有依据问题，采用修订后的证据标注v1.1，对同一批原有检索输出重新计分：

| 方法 | Recall@3 | Recall@5 | 完整证据@3 | MRR@5 |
| --- | ---: | ---: | ---: | ---: |
| 向量检索 | 28.75% | 41.25% | 27.50% | 0.266 |
| 混合检索 | 62.50% | 80.00% | 62.50% | 0.494 |
| 混合检索＋重排 | 82.50% | 93.75% | 82.50% | 0.728 |

这组结果是离线证据检索指标，不是最终答案准确率。标注修订补充了原本遗漏的等价证据，题目与旧检索输出没有变化；旧版与新版分数之差不解释为算法提升。题集已用于错误分析和方案比较，不作为后续改动的新独立测试集。

另完成100条完整服务用例：80条有依据、10条无依据、10条需澄清。提示词调整前自动检查通过98条，其中2条有依据问题被误拒答。内容复核发现部分回答在正确核心内容外添加了错误说明，随后收紧回答约束并完成6条定向验证。修改后尚未重新执行完整100题验收，不能将98%解释为回答准确率。

指标定义、标注更正与实验限制见[评测说明](docs/EVALUATION.md)。历史检索结果和重计分记录已保存在`data/evaluation/reference/`，可不调用模型直接审阅。

## 运行环境与启动

开发者实测环境：Windows 10、Python 3.13、MySQL 8.4，本地向量和重排模型运行在CPU。项目目录放在D盘时，默认模型缓存也在该项目的`.cache/huggingface`中。

以下安装用于新机器；已经配置好的开发环境不用重装依赖或重新初始化数据库。

### 1. 获取源码和依赖

```powershell
git clone https://github.com/shengmenggit/robot-rag-agent.git
Set-Location robot-rag-agent\robot_rag_agent
py -3.13 -m venv .venv
```

先从PyTorch官方CPU索引安装与记录一致的CPU版本，再安装项目直接依赖：

```powershell
.\.venv\Scripts\python.exe -m pip install "torch==2.16.0+cpu" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt`固定直接依赖版本，`requirements-lock.txt`保存开发者提供的完整`pip freeze`记录，后者含学习阶段安装但应用未使用的包，例如Redis客户端。本次发布未重新联网验证所有轮子的可用性和全新环境安装结果；出现版本问题应与该记录核对，不自动改装最新版本。

### 2. 配置本机.env与MySQL

首次配置时复制样例；已有`.env`时跳过复制，保留原配置：

```powershell
Copy-Item .env.example .env
```

编辑本机`.env`，填入自己的`DEEPSEEK_API_KEY`，确认模型名称与账号可用模型一致。`RAG_MODE=agent`启用Agent路径，`pipeline`使用固定流程；该配置读取发生在服务启动时，修改后需重启。

本机需要已安装并启动MySQL。首次创建项目数据库和账号时运行：

```powershell
.\.venv\Scripts\python.exe .\init_mysql.py
```

该脚本连接`127.0.0.1:3306`，通过隐藏输入读取本机root密码，创建`robot_rag`数据库和`robot_rag_app`项目账号，验证后把项目账号连接配置写入`.env`。root密码不会写入配置。已有项目账号时输入原项目账号密码。服务启动时会自动建立缺失的会话表，也可单独执行`conversation_store.py`检查建表。

运行时数据库配置由`conversation_store.py`直接读取项目`.env`，仅在终端设置同名环境变量不能替代该文件中的数据库配置。

### 3. 构建Chroma索引

仓库已包含与评测一致的`data/processed/chunks.json`，可直接构建索引，不必重新下载PDF：

```powershell
.\.venv\Scripts\python.exe .\chroma_store.py
```

选择`1`。预期109条记录，缺少编号、正文不一致、元数据不一致均为空列表。已有索引时程序不会自动覆盖，数据变化后先核对版本并备份旧索引再另行重建。

首次使用需要下载向量模型；重排模型在首次重排时加载或下载。下载与冷加载耗时不代表后续单次请求耗时。

### 4. 启动服务

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

- 问答页面：<http://127.0.0.1:8000/>
- 接口文档：<http://127.0.0.1:8000/docs>
- 健康检查：<http://127.0.0.1:8000/health>

主要接口为`POST /chat`、`POST /chat/stream`和`GET /sessions/{session_id}/history`。新会话请求例子：

```json
{"product_model":"S8","question":"如何清理尘盒？","session_id":null}
```

连续追问需携带上一轮返回的`session_id`。SSE的响应建立后，处理异常通过`error`事件表达，不能只凭HTTP 200判定回答成功。

当前服务以锁串行处理问答，面向本机演示；不将开发服务器直接暴露到公网。模型API调用可能产生费用。

### 5. 数据重新处理（可选）

只有需要重新解析原始说明书时才使用此流程。先从下方官方来源取得对应英文PDF，保存为`data/raw/S8.pdf`和`data/raw/Q5_Pro.pdf`，再依次运行`ingest_pdf.py`、`prepare_knowledge.py`。当前S8第10页解析依赖已验证的具体版面，并非通用多栏解析器。

更新PDF或处理代码可能改变知识块及指纹，不应覆盖旧数据后继续套用原评测结论。

## 源码入口

| 文件 | 职责 |
| --- | --- |
| api.py | HTTP接口与网页服务入口 |
| rag_service.py | 会话、问题理解、问答与保存的公共流程 |
| agent_service.py | Agent运行、回答约束、结构化输出与引用检查 |
| agent_tools.py | 绑定产品型号的说明书检索工具 |
| query_rewrite.py | 问题补全、检索关键词与澄清判断 |
| chroma_store.py | Chroma索引与向量检索 |
| bm25_search.py | 型号筛选与BM25关键词检索 |
| hybrid_search.py | 候选合并、去重与RRF排序 |
| reranker.py | 重排模型加载与候选重排 |
| conversation_store.py | MySQL会话与问答记录 |
| web/index.html | 交互页面、进度及会话历史 |

## 数据来源

- [Roborock S8官方支持页](https://support.roborock.com/hc/en-us/articles/46135371287193)
- [Roborock Q5 Pro官方支持页](https://support.roborock.com/hc/en-us/articles/46373590774809)

说明书中的品牌、产品内容归原权利人；本项目用于演示基于资料的问答。代码许可尚未选择，不为第三方说明书、模型权重或依赖授予许可。

## 已知限制

- 仅覆盖当前两份说明书，不支持实时价格、未来固件计划等资料外信息。
- 部分多栏文本与故障表格提取后仍有错位、断句风险。
- 原100题服务运行中的TEST007、TEST044因未获得关键证据而误拒答。
- 引用编号合法，不代表答案中每句话都得到引用的语义支持。
- 提示词调整改善了已发现样例，不保证彻底消除翻译、条件理解或补充内容错误。
- 当前为本地演示原型，未完成生产环境部署、鉴权和并发负载验证。

演示顺序见[演示说明](docs/DEMO.md)。
