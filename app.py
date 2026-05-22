from __future__ import annotations

from pathlib import Path

import streamlit as st

from rag.chain import answer_question
from rag.config import load_settings
from rag.loaders import load_documents_from_directory, save_uploaded_files
from rag.splitter import split_documents
from rag.vectorstore import (
    build_vector_store,
    close_vector_store,
    index_exists,
    index_has_files,
    load_vector_store,
)


st.set_page_config(page_title="本地知识库问答助手", layout="wide")


def render_sidebar(settings) -> None:
    st.sidebar.header("模型配置")
    st.sidebar.caption("可通过 .env 覆盖这些默认值")
    st.sidebar.code(
        "\n".join(
            [
                f"OLLAMA_BASE_URL={settings.ollama_base_url}",
                f"OLLAMA_CHAT_MODEL={settings.chat_model}",
                f"OLLAMA_EMBED_MODEL={settings.embed_model}",
            ]
        ),
        language="text",
    )
    st.sidebar.divider()
    st.sidebar.header("知识库目录")
    st.sidebar.write(f"上传目录：`{settings.upload_dir}`")
    st.sidebar.write(f"索引目录：`{settings.chroma_dir}`")


def render_sources(sources) -> None:
    if not sources:
        return

    st.subheader("引用来源")
    for index, source in enumerate(sources, start=1):
        title = source.get("title", f"来源 {index}")
        with st.expander(title):
            st.caption(source.get("metadata", ""))
            st.write(source.get("preview", ""))


def main() -> None:
    settings = load_settings()
    settings.ensure_directories()

    st.title("本地知识库问答助手")
    st.caption("上传 PDF、Markdown 或 TXT，构建本地向量索引，然后使用 Ollama 本地模型问答。")
    render_sidebar(settings)

    left, right = st.columns([0.95, 1.05], gap="large")

    with left:
        st.subheader("1. 上传文档")
        uploaded_files = st.file_uploader(
            "选择知识库文件",
            type=["pdf", "md", "markdown", "txt"],
            accept_multiple_files=True,
        )

        if uploaded_files:
            saved_paths = save_uploaded_files(uploaded_files, settings.upload_dir)
            st.success(f"已保存 {len(saved_paths)} 个文件。")
            for saved_path in saved_paths:
                st.write(f"- `{saved_path.name}`")

        st.subheader("2. 构建索引")
        rebuild = st.checkbox("重建索引（清空旧索引）", value=True)
        if st.button("构建 / 更新知识库", type="primary", use_container_width=True):
            try:
                documents = load_documents_from_directory(settings.upload_dir)
                if not documents:
                    st.warning("还没有可索引的文档，请先上传 PDF、Markdown 或 TXT。")
                else:
                    chunks = split_documents(documents)
                    if not chunks:
                        st.warning("文档内容为空，无法生成索引。")
                    else:
                        vector_store = build_vector_store(
                            chunks, settings=settings, reset=rebuild
                        )
                        close_vector_store(vector_store)
                        st.success(f"索引完成：读取 {len(documents)} 个文档页/文件，生成 {len(chunks)} 个文本块。")
            except Exception as exc:  # noqa: BLE001 - surface local setup errors clearly in UI
                st.error("索引构建失败。请确认 Ollama 已启动，Embedding 模型已拉取。")
                st.exception(exc)

        has_valid_index = index_exists(settings.chroma_dir)
        if has_valid_index:
            st.info("已检测到本地索引，可以开始提问。")
        elif index_has_files(settings.chroma_dir):
            st.warning("检测到旧的或损坏的 Chroma 索引，请勾选“重建索引”后重新构建。")
        else:
            st.warning("尚未检测到本地索引。")

    with right:
        st.subheader("3. 向知识库提问")
        question = st.text_area("问题", placeholder="例如：这份文档的核心结论是什么？", height=110)
        top_k = st.slider("引用片段数量", min_value=3, max_value=5, value=4)

        if st.button("生成回答", use_container_width=True):
            if not question.strip():
                st.warning("请输入一个问题。")
            elif not index_exists(settings.chroma_dir):
                st.warning("请先构建知识库索引。")
            else:
                try:
                    vector_store = load_vector_store(settings)
                    try:
                        with st.spinner("正在检索并生成回答..."):
                            result = answer_question(
                                question.strip(),
                                vector_store,
                                settings=settings,
                                top_k=top_k,
                            )
                    finally:
                        close_vector_store(vector_store)
                    st.subheader("回答")
                    st.write(result.answer)
                    render_sources(result.sources)
                except Exception as exc:  # noqa: BLE001 - show model/runtime errors to the user
                    st.error("回答生成失败。请确认 Ollama 服务、聊天模型和 Embedding 模型可用。")
                    st.exception(exc)


if __name__ == "__main__":
    main()
