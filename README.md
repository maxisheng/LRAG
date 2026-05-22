# 本地知识库问答助手

一个基于 LangChain、Ollama、Chroma 和 Streamlit 的本地 RAG 问答项目。它支持上传 PDF、Markdown 和 TXT 文档，构建本地向量索引，并使用本地 Qwen 14B 模型进行带引用来源的问答。

## 功能

- 上传 PDF、Markdown、TXT 文档
- 使用 Chroma 持久化本地向量索引
- 使用 Ollama 本地模型生成回答
- 每次回答展示 3-5 条来源片段
- `.env` 可覆盖模型、Ollama 地址和数据目录

## 环境准备

推荐使用 Python 3.11 或更新版本。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

复制环境变量示例：

```powershell
Copy-Item .env.example .env
```

拉取本地模型：

```powershell
ollama pull qwen2.5:14b
ollama pull nomic-embed-text
```

如果机器资源不足，可以把 `.env` 中的聊天模型改成：

```text
OLLAMA_CHAT_MODEL=qwen2.5:7b
```

## 启动

```powershell
streamlit run app.py
```

打开浏览器中的 Streamlit 地址后：

1. 上传 PDF、Markdown 或 TXT。
2. 点击“构建 / 更新知识库”。
3. 输入问题并生成回答。

## 配置

`.env` 支持以下配置：

```text
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_CHAT_MODEL=qwen2.5:14b
OLLAMA_EMBED_MODEL=nomic-embed-text

KB_UPLOAD_DIR=data/uploads
KB_CHROMA_DIR=data/chroma
KB_COLLECTION_NAME=local_knowledge_base
```

## Ollama 权限问题排查

如果执行 `ollama list` 或启动应用时看到类似错误：

```text
failed to create server log ... Access is denied
timed out waiting for server to start
```

可以尝试：

- 确认 Ollama 桌面应用已正常启动。
- 关闭重复运行的 Ollama 进程后重新打开。
- 检查 `C:\Users\<用户名>\AppData\Local\Ollama` 目录权限。
- 删除或重命名被占用的旧日志文件，例如 `app.log`、`app-1.log`。
- 以普通用户身份重新启动 Ollama，避免管理员和普通用户混用造成日志权限冲突。

## 测试

```powershell
pytest -q
```

当前测试覆盖文档加载、元数据保留、文本切分和本地索引目录检测。完整问答验收需要 Ollama 服务和模型可用。
