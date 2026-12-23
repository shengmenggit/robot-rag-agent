# 文件分类与复现范围

本文中的源码、数据和命令路径均相对于仓库内的`robot_rag_agent/`工程目录。
## 当前应用入口

`api.py`启动HTTP与网页服务；`rag_service.py`统一处理会话、改写、问答、保存；`agent_service.py`、`agent_tools.py`提供Agent路径。固定流程仍保留在`rag_chat.py`及rag_service的pipeline分支中。

`query_rewrite.py`、`chroma_store.py`、`bm25_search.py`、`hybrid_search.py`、`reranker.py`组成检索与候选处理；`conversation_store.py`负责MySQL记录。

## 初始化与数据

- `init_mysql.py`：交互创建本机项目数据库与账号，将项目账号配置写入.env。
- `ingest_pdf.py`：PDF提取；S8第10页包含具体版面适配。
- `prepare_knowledge.py`：清洗并切块。
- `data/processed/documents.json`：30条解析记录，不等于30个独立PDF页面，其中S8第10页拆为多个章节。
- `data/processed/chunks.json`：109个知识块，与归档评测数据指纹一致。
- 原始PDF、处理前备份、Chroma数据、模型权重和实际.env不随仓库发布。

## 检查与评测

`inspect_knowledge.py`、`inspect_pdf_layout.py`辅助检查数据；`check_conversation_store.py`会连接数据库并进行实际读写；`check_sse.py`检查运行中的流接口。两类评测脚本及候选预算对照的要求见EVALUATION.md。

原始会话级验收报告不提交公开仓库。公开数据包括题集、非会话的历史检索结果、标注审计与聚合服务结果。

## 早期学习代码

`main.py`、`llm_client.py`、`embedding_demo.py`、`semantic_search.py`、`vector_utils.py`保留学习过程，不是当前网页服务的启动入口。main.py依赖早期手工编写的data/knowledge.json，本版没有提供该早期数据；不要用运行main.py判断当前应用是否启动成功。

完整工程整体归入robot_rag_agent/；工程内部位置和源码字节不变，保留相对路径及历史源码指纹。

## 配置与依赖

.env.example只有配置名称和非敏感默认值。requirements.txt是固定版本的直接依赖；requirements-lock.txt是用户实际环境快照，包含部分本应用未使用的学习依赖。当前README的安装命令不是已经在新机器通过的安装记录。

.gitattributes保留源码及JSON原始行尾，防止检索脚本使用的字节指纹在Git检出时发生无意变化。
