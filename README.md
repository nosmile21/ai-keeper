# AI-Keeper：本地 AI 知识库与 RAG 问答系统

AI-Keeper 是一个基于本地大模型的个人知识库系统，支持本地文件上传、PDF 链接导入、GitHub README 导入、结构化总结、语义检索和 RAG 问答。项目使用 Ollama 部署本地模型，使用 Chroma 构建本地向量库，资料、原文件和索引均保存在本地。

## 项目特点

- 本地运行，不依赖云端 API
- 支持 txt / md / py / pdf 文件上传
- 支持 PDF 链接导入和 GitHub README / Markdown 导入
- 使用本地大模型生成结构化总结、标签、重要性排序和学习建议
- 支持关键词搜索、标签筛选、语义搜索和 RAG 问答
- 支持查询改写、术语增强、混合检索和 reranker 重排序
- 支持来源引用，可定位到文件名、PDF 页码、Markdown 标题、Python 函数或代码行号
- 支持上传后自动写入向量索引、删除后同步清理索引、孤儿文件处理

## 技术栈

- Python
- Gradio
- Ollama
- gpt-oss:20b
- bge-m3
- Chroma
- pypdf

## 核心功能

### 1. 资料导入

支持三种资料来源：

- 本地文件上传：txt / md / py / pdf
- PDF 链接导入：支持 arXiv PDF 等链接
- GitHub README / Markdown 导入：支持 GitHub 仓库首页、README 链接和 raw Markdown 链接

导入后，系统会自动完成：

```text
读取资料
↓
调用本地模型生成结构化总结
↓
保存资料记录和原文件
↓
文档切分 chunk
↓
生成 embedding
↓
写入 Chroma 向量库
```

### 2. 结构化总结

每份资料会生成：

- 一句话总结
- 标签
- 资料类型
- 难度
- 核心内容
- 重要性排序
- 学习建议

### 3. 检索与问答

系统支持多种检索方式：

- 关键词搜索
- 标签筛选
- Chroma 向量检索
- 查询改写
- 术语增强
- 混合检索
- reranker 重排序
- RAG 问答

RAG 流程：

```text
用户问题
↓
查询改写 / 术语增强
↓
embedding 检索相关 chunk
↓
混合检索与 reranker 重排序
↓
把 top-k chunk 和用户问题交给本地大模型
↓
生成回答并标明来源
```

### 4. 来源引用

RAG 回答会显示来源信息，例如：

- 文件名
- 资料 ID
- chunk 编号
- PDF 页码
- Markdown 标题
- Python 函数 / class
- 代码行号
- 相似度 / 综合分数

### 5. 知识库管理

支持：

- 查看知识库列表
- 查看资料详情
- 删除资料
- 删除时同步清理向量索引
- 孤儿文件扫描
- 孤儿文件重新总结并入库
- 孤儿文件删除

## 项目结构

```text
ai-keeper/
├── app.py
├── README.md
├── data/
│   ├── files/
│   ├── temp_imports/
│   ├── library.jsonl
│   └── chroma_db/
```

说明：

- `app.py`：主程序
- `data/files/`：保存上传或导入后的原文件
- `data/temp_imports/`：保存临时下载文件
- `data/library.jsonl`：保存资料记录、总结、标签等元信息
- `data/chroma_db/`：Chroma 本地向量库目录

## 运行方式

### 1. 激活环境

```bash
conda activate aikeeper
```

### 2. 安装依赖

```bash
python -m pip install gradio requests pypdf chromadb
```

### 3. 下载本地模型

```bash
ollama pull gpt-oss:20b
ollama pull bge-m3
```

### 4. 启动项目

```bash
python app.py
```

启动后，在浏览器中打开 Gradio 页面。

## 使用流程

### 上传本地资料

1. 进入“上传并总结”
2. 上传 txt / md / py / pdf 文件
3. 点击“上传、总结并入库”
4. 查看结构化总结结果

### 导入外部资料

1. 进入“外部资料导入”
2. 选择 PDF 链接或 GitHub README / Markdown
3. 输入链接
4. 点击导入
5. 系统自动总结并写入向量索引

### 智能检索与 RAG 问答

1. 进入“智能检索 / 问答”
2. 输入问题
3. 点击“检索资料片段”
4. 查看检索结果是否相关
5. 点击“基于当前检索结果生成回答”
6. 查看 RAG 回答和来源引用

## 示例问题

```text
这个训练脚本是怎么降低显存占用的？
LoRA 配置里最重要的参数有哪些？
怎么复现 mHC？
这份资料适合什么基础的人学习？
如果知识库资料不足，应该补充哪些资料？
```

## 当前限制

- 扫描版 PDF 暂不支持 OCR
- 普通网页正文导入暂不支持
- 查询改写和 reranker 会增加推理时间
- 当前主要面向个人本地知识库，不支持多用户和云端同步

## 后续可优化方向

- 支持普通网页正文提取
- 增加更强的 reranker 模型
- 增加更完整的术语表管理
- 支持更多文档格式
- 增加更完整的项目演示页面


## 界面示例

### 资料上传与结构化总结

![资料上传与结构化总结](assets/upload_summary.png)

### 智能检索与混合排序

![智能检索与混合排序](assets/smart_search.png)

### RAG 问答与来源引用

![RAG 问答](assets/rag_answer1.png)

![来源引用](assets/rag_answer2.png)
