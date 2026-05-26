import ast
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import gradio as gr
import requests
from pypdf import PdfReader

try:
    import chromadb
except ImportError:
    chromadb = None


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "gpt-oss:20b"

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FILES_DIR = DATA_DIR / "files"
TEMP_IMPORT_DIR = DATA_DIR / "temp_imports"
LIBRARY_FILE = DATA_DIR / "library.jsonl"
EMBED_URL = "http://localhost:11434/api/embed"#Ollama 的 embedding 接口
EMBED_MODEL_NAME = "bge-m3"#用 bge-m3 把文字转成向量，存到 vectors.jsonl 里；搜索时同样把查询转成向量，再算相似度排序返回结果
VECTOR_FILE = DATA_DIR / "vectors.jsonl"
CHROMA_DIR = DATA_DIR / "chroma_db"
CHROMA_COLLECTION_NAME = "ai_keeper_chunks"
CHROMA_CANDIDATE_MULTIPLIER = 4
RERANK_CANDIDATE_K = 10
RERANK_FINAL_K_DEFAULT = 5
TERM_ALIASES = {
    "显存": ["VRAM", "GPU memory", "memory footprint", "memory usage"],
    "省显存": ["VRAM reduction", "memory saving", "gradient checkpointing", "bf16", "8-bit optimizer", "QLoRA", "LoRA"],
    "降低显存": ["VRAM reduction", "GPU memory reduction", "gradient checkpointing", "bf16", "8-bit optimizer", "QLoRA", "LoRA"],
    "微调": ["fine-tuning", "finetuning", "SFT", "supervised fine-tuning"],
    "参数高效微调": ["PEFT", "parameter-efficient fine-tuning", "LoRA", "QLoRA", "Adapter", "Prefix Tuning"],
    "低秩适配": ["LoRA", "Low-Rank Adaptation"],
    "梯度检查点": ["gradient checkpointing", "activation checkpointing"],
    "量化": ["quantization", "8-bit", "4-bit", "bitsandbytes", "QLoRA"],
    "复现": ["reproduce", "reproduction", "implementation", "experiment setup", "training configuration", "code"],
    "实现": ["implementation", "code", "module", "function", "class", "pipeline"],
    "论文": ["paper", "arXiv", "method", "experiment", "appendix"],
    "附录": ["appendix", "supplementary material", "experimental details"],
    "残差": ["residual", "residual connection", "shortcut connection"],
    "超连接": ["Hyper-Connections", "hyper-connections", "HC"],
    "mhc": ["mHC", "Manifold-Constrained Hyper-Connections", "Hyper-Connections", "Birkhoff polytope", "Sinkhorn-Knopp", "residual connection"],
    "MHC": ["mHC", "Manifold-Constrained Hyper-Connections", "Hyper-Connections", "Birkhoff polytope", "Sinkhorn-Knopp", "residual connection"],
    "rag": ["RAG", "Retrieval-Augmented Generation", "retrieval", "embedding", "vector search"],
    "向量库": ["vector database", "Chroma", "FAISS", "LanceDB", "embedding index"],
    "语义搜索": ["semantic search", "embedding retrieval", "vector retrieval"],
    "重排序": ["reranker", "reranking", "cross-encoder"],
}


# =========================
# 基础工具
# =========================

def ensure_dirs():
    DATA_DIR.mkdir(exist_ok=True)
    FILES_DIR.mkdir(exist_ok=True)
    TEMP_IMPORT_DIR.mkdir(exist_ok=True)
    CHROMA_DIR.mkdir(exist_ok=True)


def read_pdf_file(file_path: str):
    try:
        reader = PdfReader(file_path)
        pages_text = []

        for page_index, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages_text.append(f"\n\n--- 第 {page_index} 页 ---\n{text}")

        full_text = "\n".join(pages_text).strip()

        if not full_text:
            return "", "这个 PDF 没有解析出文字。它可能是扫描版 PDF，暂时不支持。"

        return full_text, ""

    except Exception as e:
        return "", f"读取 PDF 失败：{e}"


def read_text_file(file_path: str):
    if not file_path:
        return "", "请先上传一个文件。"

    path = Path(file_path)
    ext = path.suffix.lower()

    if ext == ".pdf":
        return read_pdf_file(str(path))

    if ext not in [".txt", ".md", ".markdown", ".rst", ".py"]:
        return "", "暂时只支持 txt、md、py、pdf 文件。"

    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = path.read_text(encoding="gbk", errors="ignore")
    except Exception as e:
        return "", f"读取文件失败：{e}"

    if not text.strip():
        return "", "文件内容为空。"

    return text, ""


def normalize_pdf_url(url: str):
    url = (url or "").strip()

    if not url:
        raise ValueError("请输入 PDF URL。")

    parsed = urlparse(url)

    if parsed.scheme not in ["http", "https"]:
        raise ValueError("只支持 http:// 或 https:// 开头的 PDF 链接。")

    host = parsed.netloc.lower()
    path = parsed.path.strip()
    path_lower = path.lower()

    if host == "arxiv.org" and path_lower.startswith("/abs/"):
        paper_id = path.split("/abs/", 1)[1].strip("/")
        if not paper_id:
            raise ValueError("arXiv 链接缺少论文 ID。")
        return f"https://arxiv.org/pdf/{paper_id}.pdf"

    if host == "arxiv.org" and path_lower.startswith("/pdf/"):
        paper_id = path.split("/pdf/", 1)[1].strip("/")
        if not paper_id:
            raise ValueError("arXiv 链接缺少论文 ID。")
        if not paper_id.lower().endswith(".pdf"):
            paper_id = paper_id + ".pdf"
        return f"https://arxiv.org/pdf/{paper_id}"

    if path_lower.endswith(".pdf"):
        return url

    raise ValueError("当前只支持 PDF 链接或 arXiv 论文链接。")


def safe_filename_from_url(url: str, custom_filename: str = ""):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_name = (custom_filename or "").strip()

    if raw_name:
        raw_name = Path(raw_name).name
    else:
        parsed = urlparse(url)
        raw_name = Path(parsed.path).name

    if not raw_name or raw_name.lower() == ".pdf":
        raw_name = f"imported_pdf_{timestamp}.pdf"

    if not raw_name.lower().endswith(".pdf"):
        raw_name += ".pdf"

    safe_name = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9_.()（）-]+", "_", raw_name)
    safe_name = safe_name.strip("._-")

    if not safe_name or safe_name.lower() == "pdf":
        safe_name = f"imported_pdf_{timestamp}.pdf"

    if not safe_name.lower().endswith(".pdf"):
        safe_name += ".pdf"

    return f"{timestamp}_{safe_name}"


def download_pdf_from_url(url: str, custom_filename: str = ""):
    ensure_dirs()

    normalized_url = normalize_pdf_url(url)
    filename = safe_filename_from_url(normalized_url, custom_filename)
    temp_path = TEMP_IMPORT_DIR / filename
    max_bytes = 100 * 1024 * 1024
    downloaded_bytes = 0

    try:
        with requests.get(normalized_url, stream=True, timeout=60) as response:
            response.raise_for_status()

            with temp_path.open("wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue

                    downloaded_bytes += len(chunk)
                    if downloaded_bytes > max_bytes:
                        raise ValueError("PDF 文件超过 100MB，暂时不支持导入。")

                    f.write(chunk)

        if not temp_path.exists() or temp_path.stat().st_size <= 0:
            raise ValueError("PDF 下载失败：文件为空。")

        with temp_path.open("rb") as f:
            header = f.read(4)

        if header != b"%PDF":
            raise ValueError("下载内容不像 PDF 文件，文件头不是 %PDF。")

        return str(temp_path)

    except Exception:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except Exception:
                pass
        raise


def import_pdf_url_and_summarize(url: str, custom_filename: str = ""):
    temp_path = ""

    try:
        temp_path = download_pdf_from_url(url, custom_filename)
        return summarize_and_save(temp_path)
    except Exception as e:
        return f"PDF 链接导入失败：{e}"
    finally:
        if temp_path:
            path = Path(temp_path)
            if path.exists() and path.is_file():
                try:
                    path.unlink()
                except Exception:
                    pass


def normalize_github_markdown_url(url: str):
    url = (url or "").strip()

    if not url:
        raise ValueError("请输入 GitHub README / Markdown URL。")

    parsed = urlparse(url)

    if parsed.scheme not in ["http", "https"]:
        raise ValueError("只支持 http:// 或 https:// 开头的 GitHub 链接。")

    host = parsed.netloc.lower()
    path_parts = [part for part in parsed.path.strip("/").split("/") if part]

    if host == "raw.githubusercontent.com":
        return [url]

    if host != "github.com" or len(path_parts) < 2:
        raise ValueError("当前只支持 GitHub README / Markdown 链接。")

    owner = path_parts[0]
    repo = path_parts[1]

    if len(path_parts) >= 5 and path_parts[2] == "blob":
        branch = path_parts[3]
        file_path = "/".join(path_parts[4:])
        return [f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{file_path}"]

    readme_names = ["README.md", "readme.md", "README.rst", "README.txt"]

    if len(path_parts) >= 4 and path_parts[2] == "tree":
        branch = path_parts[3]
        return [
            f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{readme_name}"
            for readme_name in readme_names
        ]

    if len(path_parts) == 2:
        candidates = []
        for readme_name in readme_names:
            candidates.append(f"https://raw.githubusercontent.com/{owner}/{repo}/main/{readme_name}")
            candidates.append(f"https://raw.githubusercontent.com/{owner}/{repo}/master/{readme_name}")
        return candidates

    raise ValueError("当前只支持 GitHub README / Markdown 链接。")


def safe_markdown_filename_from_url(url: str, custom_filename: str = ""):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_name = (custom_filename or "").strip()

    if raw_name:
        raw_name = Path(raw_name).name
    else:
        parsed = urlparse(url)
        path_parts = [part for part in parsed.path.strip("/").split("/") if part]

        if parsed.netloc.lower() == "raw.githubusercontent.com" and len(path_parts) >= 4:
            owner = path_parts[0]
            repo = path_parts[1]
            filename = path_parts[-1]
            raw_name = f"{owner}_{repo}_{filename}"
        else:
            raw_name = Path(parsed.path).name

    if not raw_name:
        raw_name = f"github_readme_{timestamp}.md"

    allowed_exts = [".md", ".markdown", ".rst", ".txt"]
    if not any(raw_name.lower().endswith(ext) for ext in allowed_exts):
        raw_name += ".md"

    safe_name = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9_.()（）-]+", "_", raw_name)
    safe_name = safe_name.strip("._-")

    if not safe_name:
        safe_name = f"github_readme_{timestamp}.md"

    if not any(safe_name.lower().endswith(ext) for ext in allowed_exts):
        safe_name += ".md"

    return f"{timestamp}_{safe_name}"


def download_github_markdown(url: str, custom_filename: str = ""):
    ensure_dirs()

    candidate_urls = normalize_github_markdown_url(url)
    filename = safe_markdown_filename_from_url(candidate_urls[0], custom_filename)
    temp_path = TEMP_IMPORT_DIR / filename
    max_bytes = 5 * 1024 * 1024
    last_error = ""

    for candidate_url in candidate_urls:
        try:
            response = requests.get(
                candidate_url,
                timeout=30,
                headers={"User-Agent": "AI-Keeper"},
            )

            if response.status_code == 404:
                last_error = "没有找到 README，请确认仓库存在 main/master 分支或直接粘贴 README 的 blob/raw 链接。"
                continue

            response.raise_for_status()

            if len(response.content) > max_bytes:
                raise ValueError("文件过大，已停止导入。")

            text = response.text.strip()

            if not text:
                raise ValueError("下载内容为空。")

            html_probe = text[:200].lower()
            if "<html" in html_probe or "<!doctype html" in html_probe:
                raise ValueError("下载内容不像 Markdown 文本。")

            temp_path.write_text(text, encoding="utf-8")
            return str(temp_path), candidate_url

        except ValueError:
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except Exception:
                    pass
            raise
        except Exception as e:
            last_error = str(e)
            continue

    if temp_path.exists():
        try:
            temp_path.unlink()
        except Exception:
            pass

    if last_error:
        raise ValueError(last_error)

    raise ValueError("GitHub Markdown 下载失败。")


def import_github_markdown(url: str, custom_filename: str = ""):
    temp_path = ""
    actual_url = ""

    try:
        temp_path, actual_url = download_github_markdown(url, custom_filename)
        result = summarize_and_save(temp_path)
        return f"""
已从 GitHub 导入 Markdown：
原始链接：{url}
实际下载：{actual_url}
临时文件已处理，正式文件已由知识库保存到 data/files/

{result}
"""
    except Exception as e:
        return f"GitHub Markdown 导入失败：{e}"
    finally:
        if temp_path:
            path = Path(temp_path)
            if path.exists() and path.is_file():
                try:
                    path.unlink()
                except Exception:
                    pass


def import_external_resource(import_type: str, url: str, custom_filename: str = ""):
    import_type = (import_type or "").strip()

    if import_type == "PDF 链接":
        return import_pdf_url_and_summarize(url, custom_filename)

    if import_type == "GitHub README / Markdown":
        return import_github_markdown(url, custom_filename)

    return "请选择导入类型。"


def call_ollama(prompt: str) -> str:
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_predict": 2200,
        },
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=700)
        response.raise_for_status()
        data = response.json()
        return data.get("response", "")
    except requests.exceptions.ConnectionError:
        return "连接 Ollama 失败。请确认 Ollama 正在运行，可以先在终端执行：ollama list"
    except requests.exceptions.Timeout:
        return "模型响应超时。文件可能太长，或者模型正在加载。"
    except Exception as e:
        return f"调用模型时出错：{e}"


# =========================
# Prompt 与模型输出解析
# =========================

def build_summary_prompt(text: str) -> str:
    max_chars = 22000
    clipped_text = text[:max_chars]

    prompt = f"""
你是一个本地 AI 知识库助手。请把资料整理成适合学习和复习的结构化笔记。

目标：输出效果要接近“人工学习笔记”，不是论文摘要，也不是泛泛总结。
重点是：步骤清楚、解释够用、能看懂怎么做。

请只输出一个 JSON 对象，不要输出 Markdown，不要输出代码块，不要输出额外解释。

JSON 格式必须如下：

{{
  "summary": "用一句话总结这份资料",
  "tags": ["标签1", "标签2", "标签3"],
  "doc_type": "论文/博客/代码/笔记/教程/其他",
  "difficulty": "入门/中等/偏难",
  "core_points": [
    {{
      "title": "步骤或核心点标题",
      "detail": "用 2-4 句话解释这一步具体做了什么，涉及哪些函数、公式、参数或模块，为什么这一步重要。"
    }}
  ],
  "importance": [
    {{
      "rank": 1,
      "item": "最重要的步骤或知识点",
      "reason": "用 2-3 句话说明为什么它最重要。"
    }},
    {{
      "rank": 2,
      "item": "第二重要的步骤或知识点",
      "reason": "用 2-3 句话说明为什么重要。"
    }},
    {{
      "rank": 3,
      "item": "第三重要的步骤或知识点",
      "reason": "用 2-3 句话说明为什么重要。"
    }}
  ],
  "learning_advice": {{
    "适用人群": "结合资料内容写清楚需要哪些基础，以及适合什么学习目标的人。",
    "学习路径": "给出可执行的学习顺序，例如先运行脚本、观察日志、再修改哪些参数、看哪些结果。",
    "拓展": "结合资料里的技术点给出后续拓展方向，例如相关方法、可替换模块、可复现实验、可继续学习的主题。"
  }}
}}

输出要求：
1. core_points 必须写 6-10 条。
2. 每条 core_points 的 detail 不能只写一句话，必须解释具体做法。
3. 如果资料是代码，core_points 要按执行流程写，例如：环境设置、配置参数、加载分词器、读取数据、格式化数据、tokenize、加载模型、配置 LoRA、训练参数、Trainer 初始化、开始训练、保存结果。
4. 如果资料是论文，core_points 要按理解流程写，例如：问题背景、核心思想、方法结构、关键公式、算法流程、实验设计、结论、局限性。
5. importance 固定写 3 条，选择最关键的 3 个步骤或知识点。
6. learning_advice 必须非常具体，必须包含：
   - 适用人群：需要哪些基础 + 适合什么目标
   - 学习路径：按什么顺序学 + 具体做什么实验/观察什么结果
   - 拓展：后续可以学什么相关技术 + 可以怎么改代码或复现实验
7. learning_advice 禁止使用以下泛泛表达：
   - “适合希望快速理解资料流程的人”
   - “先看核心内容，再看重要性排序”
   - “围绕最重要步骤进一步搜索”
   - “可以进一步学习相关内容”
8. 不要写“暂无”。
9. 不要输出 detailed_summary。
10. 不要输出 method_steps。
11. 标签最多 8 个。

参考输出风格如下，不要照抄内容，只模仿详细程度：

core_points 示例：
[
  {{
    "title": "加载并配置分词器",
    "detail": "使用 AutoTokenizer.from_pretrained 加载本地 Qwen3-8B 分词器，并设置 pad_token 为 eos_token，避免训练时 padding 报错。padding_side 设置为 right，表示在序列右侧补齐，比较符合 causal language model 的训练习惯。这一步的作用是把原始文本转成模型能处理的 token id。"
  }},
  {{
    "title": "LoRA 配置",
    "detail": "使用 LoraConfig 设置 r、lora_alpha、lora_dropout 和 target_modules。r 决定低秩矩阵的秩，直接影响可训练参数量和显存占用；target_modules 决定 LoRA 插入到哪些投影层，通常会选择 q_proj、k_proj、v_proj、o_proj 等注意力相关模块。这一步是微调效果和资源消耗的关键。"
  }}
]

importance 示例：
[
  {{
    "rank": 1,
    "item": "LoRA 配置",
    "reason": "LoRA 决定哪些参数参与训练，也决定显存占用和微调效果。target_modules、r 和 alpha 设置不合理，会导致训练效果差或资源占用过高。"
  }},
  {{
    "rank": 2,
    "item": "训练参数设置",
    "reason": "学习率、batch size、梯度累积和优化器会直接影响训练稳定性。参数过大可能显存爆炸，参数过小则训练过慢或收敛不好。"
  }},
  {{
    "rank": 3,
    "item": "Trainer 初始化",
    "reason": "Trainer 把模型、数据集、训练参数和 data_collator 连接起来，是实际训练流程的入口。这里配置错误会导致数据无法正确送入模型。"
  }}
]

learning_advice 示例：
{{
  "适用人群": "具备 PyTorch 与 HuggingFace 基础，对 Transformer 结构有一定了解，想快速体验 LoRA 微调或本地大模型训练流程的人。",
  "学习路径": "先跑一次完整脚本，确认数据能正常读取、模型能加载、GPU 显存没有溢出；然后观察 Trainer 日志、loss 变化和保存目录；随后尝试修改 LoraConfig 中的 r、lora_alpha、target_modules，或者修改 TrainingArguments 中的 batch_size、gradient_accumulation_steps、learning_rate，比较训练速度和显存变化。",
  "拓展": "继续学习 PEFT 中的 Adapter、QLoRA、Prefix Tuning 等参数高效微调方法；尝试把同一套训练流程迁移到不同数据集或不同 Qwen/Llama 模型；进一步研究 8-bit optimizer、gradient checkpointing、bf16 对显存和速度的影响。"
}}

资料内容如下：

{clipped_text}
"""
    return prompt

def normalize_list(value):
    if isinstance(value, list):
        result = []
        for item in value:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content") or item.get("advice") or item.get("item") or ""
            else:
                text = str(item)
            text = text.strip()
            if text:
                result.append(text)
        return result

    if isinstance(value, str):
        parts = re.split(r"[,，;；\n]", value)
        return [part.strip() for part in parts if part.strip()]

    return []


def normalize_learning_advice(value):
    if isinstance(value, dict):
        result = []

        for key in ["适用人群", "学习路径", "拓展"]:
            text = str(value.get(key, "")).strip()
            if text:
                result.append(f"{key}：{text}")

        return result

    if isinstance(value, list):
        result = []

        for item in value:
            if isinstance(item, dict):
                for key in ["适用人群", "学习路径", "拓展"]:
                    text = str(item.get(key, "")).strip()
                    if text:
                        result.append(f"{key}：{text}")
            else:
                text = str(item).strip()
                if text:
                    result.append(text)

        return result

    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []

        # 如果模型把三条建议写成一整段，尽量按关键词切开
        parts = re.split(r"(?=适用人群[:：]|学习路径[:：]|拓展[:：])", text)
        parts = [part.strip(" \n-•") for part in parts if part.strip(" \n-•")]

        if parts:
            return parts

        return [text]

    return []


def normalize_core_points(value):
    core_points = []

    if isinstance(value, list):
        items = value
    elif isinstance(value, str):
        items = normalize_list(value)
    else:
        items = []

    for item in items:
        if isinstance(item, dict):
            title = str(
                item.get("title")
                or item.get("step")
                or item.get("item")
                or item.get("point")
                or item.get("name")
                or ""
            ).strip()
            detail = str(
                item.get("detail")
                or item.get("description")
                or item.get("summary")
                or item.get("reason")
                or item.get("how")
                or ""
            ).strip()
        else:
            raw = str(item).strip()
            parts = re.split(r"[:：]", raw, maxsplit=1)
            if len(parts) == 2:
                title, detail = parts[0].strip(), parts[1].strip()
            else:
                title, detail = raw, ""

        if title or detail:
            core_points.append({
                "title": title or "核心内容",
                "detail": detail,
            })

    return core_points


def parse_ranked_text(text, fallback_rank):
    text = str(text).strip()
    rank = fallback_rank

    match = re.match(r"^\s*(\d+)[.、)）]?\s*(.*)$", text)
    if match:
        rank = int(match.group(1))
        text = match.group(2).strip()

    parts = re.split(r"[:：]", text, maxsplit=1)
    if len(parts) == 2:
        item = parts[0].strip()
        reason = parts[1].strip()
    else:
        item = text
        reason = ""

    return rank, item, reason


def normalize_importance(value):
    importance = []

    if isinstance(value, list):
        items = value
    elif isinstance(value, str):
        items = normalize_list(value)
    else:
        items = []

    for index, item in enumerate(items, start=1):
        if isinstance(item, dict):
            try:
                rank = int(item.get("rank", index))
            except (TypeError, ValueError):
                rank = index

            key_item = str(
                item.get("item")
                or item.get("step")
                or item.get("title")
                or item.get("point")
                or item.get("name")
                or ""
            ).strip()
            reason = str(
                item.get("reason")
                or item.get("detail")
                or item.get("description")
                or ""
            ).strip()
        else:
            rank, key_item, reason = parse_ranked_text(item, index)

        if key_item or reason:
            importance.append({
                "rank": rank,
                "item": key_item or "关键步骤/知识点",
                "reason": reason,
            })

    importance.sort(key=lambda item: item.get("rank", 999))
    return importance[:3]


def markdown_table_cell(value):
    return str(value or "").replace("\n", " ").replace("|", "\\|").strip()


def extract_json_object(raw: str):
    raw = (raw or "").strip()

    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        pass

    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        json_text = raw[start : end + 1]
        try:
            data = json.loads(json_text)
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            return {}

    return {}


def parse_summary_json(model_output: str):
    raw = (model_output or "").strip()
    data = extract_json_object(raw)

    tags = normalize_list(data.get("tags", []))[:8]
    core_points = normalize_core_points(data.get("core_points", []))[:10]
    importance = normalize_importance(data.get("importance", []))
    learning_advice = normalize_learning_advice(data.get("learning_advice", []))[:3]

    doc_type = str(data.get("doc_type", "其他")).strip()
    if doc_type not in ["论文", "博客", "代码", "笔记", "教程", "其他"]:
        doc_type = "其他"

    difficulty = str(data.get("difficulty", "中等")).strip()
    if difficulty not in ["入门", "中等", "偏难"]:
        difficulty = "中等"

    summary = str(data.get("summary", "")).strip()
    if not summary:
        summary = raw[:500] if raw else "模型没有生成有效摘要。"

    if not core_points:
        core_points = [{"title": "模型未能解析出核心步骤", "detail": "建议缩短输入资料后重新总结，或检查模型原始输出是否为合法 JSON。"}]

    if not importance and core_points:
        importance = [
            {
                "rank": index,
                "item": point.get("title", f"核心步骤 {index}"),
                "reason": point.get("detail", "该步骤是理解资料流程的关键。"),
            }
            for index, point in enumerate(core_points[:3], start=1)
        ]

    if not learning_advice:
        # 只有模型真的没给学习建议时才兜底；这里尽量写得具体一点，不再用泛话
        learning_advice = [
            "适用人群：适合已经具备相关编程和深度学习基础，并希望通过该资料理解具体实现流程的人。",
            "学习路径：先完整阅读核心内容，确认每一步输入、输出和关键参数；再回到原文或代码中逐段核对；最后选择 1-2 个关键配置进行修改实验，观察结果变化。",
            "拓展：围绕资料中最重要的技术点继续学习相邻方法，并尝试在新的数据、模型或实验设置中复现。",
        ]

    return {
        "summary": summary,
        "tags": tags,
        "doc_type": doc_type,
        "difficulty": difficulty,
        "core_points": core_points,
        "importance": importance,
        "learning_advice": learning_advice,
        "raw_model_output": raw,
    }


# =========================
# 展示与保存
# =========================

def format_entry_full(entry):
    tags = normalize_list(entry.get("tags", []))
    core_points = normalize_core_points(entry.get("core_points", []))
    importance = normalize_importance(entry.get("importance", []))
    learning_advice = normalize_learning_advice(entry.get("learning_advice", []))

    tags_text = "、".join(tags) if tags else "无"

    if core_points:
        core_points_lines = []
        for index, point in enumerate(core_points, start=1):
            title = point.get("title", "核心内容").strip()
            detail = point.get("detail", "").strip()
            if detail:
                core_points_lines.append(f"{index}. **{title}**\n   - {detail}")
            else:
                core_points_lines.append(f"{index}. **{title}**")
        core_points_text = "\n".join(core_points_lines)
    else:
        core_points_text = "无"

    if importance:
        rows = [
            "| 排名 | 步骤/知识点 | 重要性原因 |",
            "|---|---|---|",
        ]
        for index, item in enumerate(importance, start=1):
            rows.append(
                "| {rank} | {item} | {reason} |".format(
                    rank=markdown_table_cell(item.get("rank", index)),
                    item=markdown_table_cell(item.get("item", "")),
                    reason=markdown_table_cell(item.get("reason", "")),
                )
            )
        importance_text = "\n".join(rows)
    else:
        importance_text = "无"

    if learning_advice:
        learning_text = "\n".join([f"- {item}" for item in learning_advice])
    else:
        learning_text = "无"

    return f"""
# AI 总结

## 一句话总结
{entry.get("summary", "暂无")}

## 标签
{tags_text}

## 资料类型
{entry.get("doc_type", "其他")}

## 难度
{entry.get("difficulty", "中等")}

## 核心内容
{core_points_text}

## 重要性排序
{importance_text}

## 学习建议
{learning_text}
"""


def generate_entry_id():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def save_entry(original_file_path: str, summary_data: dict, raw_model_output: str = ""):
    ensure_dirs()

    source_path = Path(original_file_path)
    file_id = generate_entry_id()
    safe_name = source_path.name.replace(" ", "_")
    saved_file_name = f"{file_id}_{safe_name}"
    saved_file_path = FILES_DIR / saved_file_name

    shutil.copy2(source_path, saved_file_path)

    entry = {
        "id": file_id,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "original_filename": source_path.name,
        "saved_path": str(saved_file_path),
        "model": MODEL_NAME,
        "summary": summary_data.get("summary", ""),
        "tags": summary_data.get("tags", []),
        "doc_type": summary_data.get("doc_type", "其他"),
        "difficulty": summary_data.get("difficulty", "中等"),
        "core_points": summary_data.get("core_points", []),
        "importance": summary_data.get("importance", []),
        "learning_advice": summary_data.get("learning_advice", []),
        "raw_model_output": raw_model_output,
    }

    with LIBRARY_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return entry


def save_existing_file_entry(existing_file_path: str, summary_data: dict, raw_model_output: str = ""):
    ensure_dirs()

    source_path = Path(existing_file_path)
    file_id = generate_entry_id()

    entry = {
        "id": file_id,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "original_filename": source_path.name,
        "saved_path": str(source_path),
        "model": MODEL_NAME,
        "summary": summary_data.get("summary", ""),
        "tags": summary_data.get("tags", []),
        "doc_type": summary_data.get("doc_type", "其他"),
        "difficulty": summary_data.get("difficulty", "中等"),
        "core_points": summary_data.get("core_points", []),
        "importance": summary_data.get("importance", []),
        "learning_advice": summary_data.get("learning_advice", []),
        "raw_model_output": raw_model_output,
    }

    with LIBRARY_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return entry


def summarize_and_save(file_path: str):
    text, error = read_text_file(file_path)

    if error:
        return error

    prompt = build_summary_prompt(text)
    model_output = call_ollama(prompt)

    if not model_output.strip():
        return "模型没有返回内容。"

    summary_data = parse_summary_json(model_output)
    entry = save_entry(file_path, summary_data, model_output)
    index_message = index_entry_with_message(entry)

    result = f"""
已保存到本地知识库。

资料 ID：{entry["id"]}
原文件名：{entry["original_filename"]}
保存位置：{entry["saved_path"]}
使用模型：{entry["model"]}
语义索引：{index_message}

====================
AI 结构化总结结果
====================

{format_entry_full(entry)}
"""
    return result


# =========================
# 知识库读写
# =========================

def load_library_entries():
    ensure_dirs()

    if not LIBRARY_FILE.exists():
        return []

    entries = []
    with LIBRARY_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    return entries


def save_library_entries(entries):
    ensure_dirs()

    with LIBRARY_FILE.open("w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def show_library():
    entries = load_library_entries()

    if not entries:
        return "目前还没有保存任何资料。"

    lines = ["# 已保存资料", ""]

    for i, entry in enumerate(reversed(entries), start=1):
        summary_preview = entry.get("summary", "").replace("\n", " ")
        if len(summary_preview) > 120:
            summary_preview = summary_preview[:120] + "..."

        tags = normalize_list(entry.get("tags", []))
        tags_text = "、".join(tags) if tags else "无"

        lines.append(f"## {i}. {entry.get('original_filename', '未知文件')}")
        lines.append(f"- ID：`{entry.get('id', '')}`")
        lines.append(f"- 保存时间：{entry.get('created_at', '')}")
        lines.append(f"- 使用模型：{entry.get('model', '')}")
        lines.append(f"- 资料类型：{entry.get('doc_type', '其他')}")
        lines.append(f"- 难度：{entry.get('difficulty', '中等')}")
        lines.append(f"- 标签：{tags_text}")
        lines.append(f"- 摘要预览：{summary_preview}")
        lines.append("")

    return "\n".join(lines)


# =========================
# 搜索与筛选
# =========================

def get_file_text_for_search(saved_path: str):
    if not saved_path:
        return ""

    path = Path(saved_path)
    if not path.exists() or not path.is_file():
        return ""

    text, error = read_text_file(str(path))
    if error:
        return ""
    return text[:15000]


def search_library(query: str):
    entries = load_library_entries()

    if not entries:
        return "目前知识库里还没有资料，无法搜索。"

    query = (query or "").strip()

    if not query:
        return "请输入要搜索的关键词，比如：LoRA、Transformer、RAG、Qwen。"

    query_lower = query.lower()
    matched_entries = []

    for entry in entries:
        filename = entry.get("original_filename", "")
        summary = entry.get("summary", "")
        saved_path = entry.get("saved_path", "")
        file_text = get_file_text_for_search(saved_path)

        tags_text = " ".join(normalize_list(entry.get("tags", [])))
        core_points = normalize_core_points(entry.get("core_points", []))
        core_points_text = " ".join([
            f"{point.get('title', '')} {point.get('detail', '')}"
            for point in core_points
        ])
        importance = normalize_importance(entry.get("importance", []))
        importance_text = " ".join([
            f"{item.get('item', '')} {item.get('reason', '')}"
            for item in importance
        ])
        learning_advice_text = " ".join(
            normalize_learning_advice(entry.get("learning_advice", []))
        )

        search_area = f"""
{filename}
{summary}
{tags_text}
{entry.get("doc_type", "")}
{entry.get("difficulty", "")}
{core_points_text}
{importance_text}
{learning_advice_text}
{file_text}
""".lower()

        if query_lower in search_area:
            matched_entries.append(entry)

    if not matched_entries:
        return f"没有找到包含关键词「{query}」的资料。"

    lines = [f"# 搜索结果：{query}", "", f"共找到 {len(matched_entries)} 条资料。", ""]

    for i, entry in enumerate(reversed(matched_entries), start=1):
        summary_preview = entry.get("summary", "").replace("\n", " ")
        if len(summary_preview) > 300:
            summary_preview = summary_preview[:300] + "..."

        tags = normalize_list(entry.get("tags", []))
        tags_text = "、".join(tags) if tags else "无"

        lines.append(f"## {i}. {entry.get('original_filename', '未知文件')}")
        lines.append(f"- ID：`{entry.get('id', '')}`")
        lines.append(f"- 保存时间：{entry.get('created_at', '')}")
        lines.append(f"- 使用模型：{entry.get('model', '')}")
        lines.append(f"- 资料类型：{entry.get('doc_type', '其他')}")
        lines.append(f"- 难度：{entry.get('difficulty', '中等')}")
        lines.append(f"- 标签：{tags_text}")
        lines.append("")
        lines.append("**摘要预览：**")
        lines.append("")
        lines.append(summary_preview)
        lines.append("")
        lines.append("---")
        lines.append("")

    return "\n".join(lines)


def list_all_tags():
    entries = load_library_entries()

    if not entries:
        return "目前知识库里还没有资料。"

    tag_counts = {}

    for entry in entries:
        tags = normalize_list(entry.get("tags", []))
        for tag in tags:
            tag_counts[tag] = tag_counts.get(tag, 0) + 1

    if not tag_counts:
        return "目前还没有结构化标签。旧资料可能需要重新总结后才会有标签。"

    sorted_tags = sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)
    lines = ["# 当前知识库标签", ""]

    for tag, count in sorted_tags:
        lines.append(f"- {tag}：{count} 条")

    return "\n".join(lines)


def filter_library(tag_query: str, doc_type: str, difficulty: str):
    entries = load_library_entries()

    if not entries:
        return "目前知识库里还没有资料。"

    tag_query = (tag_query or "").strip()
    tag_keywords = [
        item.strip().lower()
        for item in re.split(r"[,，;；\n]", tag_query)
        if item.strip()
    ]

    doc_type = doc_type or "全部"
    difficulty = difficulty or "全部"

    matched_entries = []

    for entry in entries:
        tags = normalize_list(entry.get("tags", []))
        tags_lower = [tag.lower() for tag in tags]

        if tag_keywords:
            tag_hit = True
            for keyword in tag_keywords:
                if not any(keyword in tag for tag in tags_lower):
                    tag_hit = False
                    break
            if not tag_hit:
                continue

        if doc_type != "全部" and entry.get("doc_type", "其他") != doc_type:
            continue

        if difficulty != "全部" and entry.get("difficulty", "中等") != difficulty:
            continue

        matched_entries.append(entry)

    if not matched_entries:
        return "没有找到符合筛选条件的资料。"

    lines = ["# 标签筛选结果", "", f"共找到 {len(matched_entries)} 条资料。", ""]

    for i, entry in enumerate(reversed(matched_entries), start=1):
        tags = normalize_list(entry.get("tags", []))
        tags_text = "、".join(tags) if tags else "无"

        summary_preview = entry.get("summary", "").replace("\n", " ")
        if len(summary_preview) > 200:
            summary_preview = summary_preview[:200] + "..."

        lines.append(f"## {i}. {entry.get('original_filename', '未知文件')}")
        lines.append(f"- ID：`{entry.get('id', '')}`")
        lines.append(f"- 保存时间：{entry.get('created_at', '')}")
        lines.append(f"- 资料类型：{entry.get('doc_type', '其他')}")
        lines.append(f"- 难度：{entry.get('difficulty', '中等')}")
        lines.append(f"- 标签：{tags_text}")
        lines.append(f"- 摘要：{summary_preview}")
        lines.append("")
        lines.append("---")
        lines.append("")

    return "\n".join(lines)

# =========================
# 语义搜索：Embedding 索引与检索
# =========================

def call_ollama_embed(text: str):
    text = (text or "").strip()
    if not text:
        raise ValueError("不能对空文本生成 embedding。")

    payload = {
        "model": EMBED_MODEL_NAME,
        "input": text,
    }

    try:
        response = requests.post(EMBED_URL, json=payload, timeout=300)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.ConnectionError as e:
        raise RuntimeError("连接 Ollama embedding 接口失败，请确认 Ollama 正在运行。") from e
    except Exception as e:
        raise RuntimeError(f"调用 embedding 模型失败：{e}") from e

    embeddings = data.get("embeddings")
    if isinstance(embeddings, list) and embeddings:
        first = embeddings[0]
        if isinstance(first, list) and first:
            return [float(x) for x in first]

    embedding = data.get("embedding")
    if isinstance(embedding, list) and embedding:
        return [float(x) for x in embedding]

    raise RuntimeError(f"embedding 返回格式异常：{data}")


def cosine_similarity(vec_a, vec_b):
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0

    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0

    for a, b in zip(vec_a, vec_b):
        dot += a * b
        norm_a += a * a
        norm_b += b * b

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot / ((norm_a ** 0.5) * (norm_b ** 0.5))


def split_paragraphs(text: str):
    parts = re.split(r"\n\s*\n+", text or "")
    return [part.strip() for part in parts if part.strip()]


def chunk_long_text(text: str, max_chars: int = 1200, overlap: int = 150):
    text = (text or "").strip()
    if not text:
        return []

    chunks = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + max_chars, length)
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= length:
            break

        start = max(0, end - overlap)

    return chunks


def chunk_text(text: str, max_chars: int = 1200, overlap: int = 150):
    text = (text or "").strip()#切分文档，因为pdf和长文本的embedding可能会超长，导致生成embedding失败，所以先切分成小块，生成embedding后再做语义搜索时可以更细粒度地匹配到相关内容，重叠可以减少上下文断裂。
    return chunk_long_text(text, max_chars=max_chars, overlap=overlap)


def get_file_ext_from_entry(entry):
    saved_path = str(entry.get("saved_path", "") or "")
    original_filename = str(entry.get("original_filename", "") or "")

    ext = Path(saved_path).suffix.lower()
    if ext:
        return ext

    return Path(original_filename).suffix.lower()


def make_source_label(record_or_chunk):
    chunk_index = record_or_chunk.get("chunk_index", "")
    chunk_suffix = f" / chunk {chunk_index}" if chunk_index != "" else ""

    page_number = record_or_chunk.get("page_number")
    code_symbol = str(record_or_chunk.get("code_symbol", "") or "").strip()
    section_title = str(record_or_chunk.get("section_title", "") or "").strip()
    source_type = str(record_or_chunk.get("source_type", "") or "").strip()
    start_line = record_or_chunk.get("start_line")
    end_line = record_or_chunk.get("end_line")

    if page_number not in [None, ""]:
        return f"第 {page_number} 页{chunk_suffix}"

    if code_symbol:
        label = code_symbol
        if code_symbol.startswith("function: "):
            label = "函数：" + code_symbol.split(": ", 1)[1]
        elif code_symbol.startswith("async function: "):
            label = "异步函数：" + code_symbol.split(": ", 1)[1]
        elif code_symbol.startswith("class: "):
            label = "类：" + code_symbol.split(": ", 1)[1]
        else:
            label = "代码：" + code_symbol

        if start_line and end_line:
            label += f" / 行 {start_line}-{end_line}"
        elif start_line:
            label += f" / 行 {start_line}"

        return f"{label}{chunk_suffix}"

    if section_title:
        if source_type == "text_paragraph":
            return f"{section_title}{chunk_suffix}"

        label = f"标题：{section_title}"
        if start_line and end_line:
            label += f" / 行 {start_line}-{end_line}"
        elif start_line:
            label += f" / 行 {start_line}"
        return f"{label}{chunk_suffix}"

    return f"chunk {chunk_index}"


def get_record_source_label(record):
    return str(record.get("source_label", "") or "").strip() or make_source_label(record)


def build_embedding_metadata_prefix(entry):
    tags_text = "、".join(normalize_list(entry.get("tags", [])))

    core_points = normalize_core_points(entry.get("core_points", []))
    core_points_text = "\n".join([
        f"{index}. {point.get('title', '')}：{point.get('detail', '')}"
        for index, point in enumerate(core_points, start=1)
    ])

    importance = normalize_importance(entry.get("importance", []))
    importance_text = "\n".join([
        f"{item.get('rank', index)}. {item.get('item', '')}：{item.get('reason', '')}"
        for index, item in enumerate(importance, start=1)
    ])

    learning_advice_text = "\n".join(
        normalize_learning_advice(entry.get("learning_advice", []))
    )

    metadata_prefix = f"""
文件名：{entry.get("original_filename", "")}
资料类型：{entry.get("doc_type", "")}
难度：{entry.get("difficulty", "")}
标签：{tags_text}

一句话总结：
{entry.get("summary", "")}

核心内容：
{core_points_text}

重要性排序：
{importance_text}

学习建议：
{learning_advice_text}
""".strip()

    return metadata_prefix[:5000]


def build_structured_chunks(entry, max_chars=1200, overlap=150, max_chunks_per_doc=12):
    entry_id = str(entry.get("id", "") or "").strip()
    original_filename = entry.get("original_filename", "")
    doc_type = entry.get("doc_type", "其他")
    difficulty = entry.get("difficulty", "中等")
    tags = entry.get("tags", [])
    summary = entry.get("summary", "")
    metadata_prefix = build_embedding_metadata_prefix(entry)
    saved_path = entry.get("saved_path", "")
    ext = get_file_ext_from_entry(entry)
    structured_chunks = []

    def add_chunk(raw_text, source_type="", page_number=None, section_title="", code_symbol="", start_line=None, end_line=None):
        if len(structured_chunks) >= max_chunks_per_doc:
            return

        for piece in chunk_long_text(raw_text, max_chars=max_chars, overlap=overlap):
            if len(structured_chunks) >= max_chunks_per_doc:
                break

            piece = piece.strip()
            if not piece:
                continue

            chunk_index = len(structured_chunks)
            text = f"{metadata_prefix}\n\n正文片段：\n{piece}" if metadata_prefix else piece
            record = {
                "entry_id": entry_id,
                "chunk_index": chunk_index,
                "original_filename": original_filename,
                "doc_type": doc_type,
                "difficulty": difficulty,
                "tags": tags,
                "summary": summary,
                "text": text,
                "source_type": source_type,
                "source_label": "",
                "page_number": page_number,
                "section_title": section_title,
                "code_symbol": code_symbol,
                "start_line": start_line,
                "end_line": end_line,
            }
            record["source_label"] = make_source_label(record)
            structured_chunks.append(record)

    try:
        path = Path(saved_path) if saved_path else None

        if path and path.exists() and path.is_file() and ext == ".pdf":
            reader = PdfReader(str(path))
            for page_index, page in enumerate(reader.pages, start=1):
                page_text = page.extract_text() or ""
                for paragraph in split_paragraphs(page_text):
                    add_chunk(
                        paragraph,
                        source_type="pdf_page",
                        page_number=page_index,
                        section_title="",
                        code_symbol="",
                    )

        elif path and path.exists() and path.is_file() and ext == ".md":
            text, error = read_text_file(str(path))
            if error:
                raise RuntimeError(error)

            lines = text.splitlines()
            sections = []
            current_title = ""
            current_start = 1
            current_lines = []

            for line_index, line in enumerate(lines, start=1):
                if re.match(r"^\s{0,3}#{1,6}\s+\S", line):
                    if current_lines:
                        sections.append((current_title or "正文开头", current_start, line_index - 1, "\n".join(current_lines)))
                    current_title = line.strip()
                    current_start = line_index
                    current_lines = [line]
                else:
                    if not current_lines:
                        current_start = line_index
                    current_lines.append(line)

            if current_lines:
                sections.append((current_title or "正文", current_start, len(lines), "\n".join(current_lines)))

            for section_title, start_line, end_line, section_text in sections:
                add_chunk(
                    section_text,
                    source_type="markdown_section",
                    section_title=section_title,
                    start_line=start_line,
                    end_line=end_line,
                )

        elif path and path.exists() and path.is_file() and ext == ".py":
            text, error = read_text_file(str(path))
            if error:
                raise RuntimeError(error)

            lines = text.splitlines()

            try:
                tree = ast.parse(text)
                symbols = [
                    node
                    for node in tree.body
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                ]

                for node in sorted(symbols, key=lambda item: item.lineno):
                    start_line = node.lineno
                    end_line = getattr(node, "end_lineno", start_line)
                    source_text = "\n".join(lines[start_line - 1:end_line])

                    if isinstance(node, ast.ClassDef):
                        code_symbol = f"class: {node.name}"
                    elif isinstance(node, ast.AsyncFunctionDef):
                        code_symbol = f"async function: {node.name}"
                    else:
                        code_symbol = f"function: {node.name}"

                    add_chunk(
                        source_text,
                        source_type="python_symbol",
                        code_symbol=code_symbol,
                        start_line=start_line,
                        end_line=end_line,
                    )

                if not symbols:
                    raise RuntimeError("没有找到顶层 class/function。")
            except Exception:
                for paragraph_index, paragraph in enumerate(split_paragraphs(text), start=1):
                    add_chunk(
                        paragraph,
                        source_type="python_text",
                        section_title=f"段落 {paragraph_index}",
                    )

        elif path and path.exists() and path.is_file():
            text, error = read_text_file(str(path))
            if error:
                raise RuntimeError(error)

            for paragraph_index, paragraph in enumerate(split_paragraphs(text), start=1):
                add_chunk(
                    paragraph,
                    source_type="text_paragraph",
                    section_title=f"段落 {paragraph_index}",
                )

    except Exception:
        structured_chunks = []

    if structured_chunks:
        return structured_chunks[:max_chunks_per_doc]

    fallback_text = build_embedding_source_text(entry)
    for chunk in chunk_text(fallback_text, max_chars=max_chars, overlap=overlap)[:max_chunks_per_doc]:
        add_chunk(chunk, source_type="plain_text")

    return structured_chunks[:max_chunks_per_doc]


def build_embedding_source_text(entry):#每条资料里哪些内容要参与语义搜索。
    tags_text = "、".join(normalize_list(entry.get("tags", [])))

    core_points = normalize_core_points(entry.get("core_points", []))
    core_points_text = "\n".join([
        f"{index}. {point.get('title', '')}：{point.get('detail', '')}"
        for index, point in enumerate(core_points, start=1)
    ])

    importance = normalize_importance(entry.get("importance", []))
    importance_text = "\n".join([
        f"{item.get('rank', index)}. {item.get('item', '')}：{item.get('reason', '')}"
        for index, item in enumerate(importance, start=1)
    ])

    learning_advice_text = "\n".join(
        normalize_learning_advice(entry.get("learning_advice", []))
    )

    saved_path = entry.get("saved_path", "")
    file_text = ""

    if saved_path:
        text, error = read_text_file(saved_path)
        if not error:
            file_text = text[:20000]

    metadata_text = f"""
文件名：{entry.get("original_filename", "")}
资料类型：{entry.get("doc_type", "")}
难度：{entry.get("difficulty", "")}
标签：{tags_text}

一句话总结：
{entry.get("summary", "")}

核心内容：
{core_points_text}

重要性排序：
{importance_text}

学习建议：
{learning_advice_text}
""".strip()

    if file_text:
        return metadata_text + "\n\n原文内容：\n" + file_text

    return metadata_text


def get_chroma_client():
    ensure_dirs()

    if chromadb is None:
        raise RuntimeError("缺少 chromadb 依赖，请先执行：python -m pip install chromadb")

    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_chroma_collection():
    client = get_chroma_client()
    return client.get_or_create_collection(name=CHROMA_COLLECTION_NAME)


def reset_chroma_collection():
    client = get_chroma_client()

    try:
        client.delete_collection(name=CHROMA_COLLECTION_NAME)
    except Exception:
        pass

    return client.get_or_create_collection(name=CHROMA_COLLECTION_NAME)


def chroma_id_for_chunk(entry_id: str, chunk_index):
    return f"{entry_id}__chunk_{chunk_index}"


def metadata_int_value(value):
    if value in [None, ""]:
        return -1

    try:
        return int(value)
    except (TypeError, ValueError):
        return -1


def chunk_to_chroma_metadata(chunk):
    tags = normalize_list(chunk.get("tags", []))

    return {
        "entry_id": str(chunk.get("entry_id", "") or ""),
        "chunk_index": metadata_int_value(chunk.get("chunk_index", -1)),
        "original_filename": str(chunk.get("original_filename", "") or ""),
        "doc_type": str(chunk.get("doc_type", "其他") or "其他"),
        "difficulty": str(chunk.get("difficulty", "中等") or "中等"),
        "tags_text": "、".join(tags),
        "tags_json": json.dumps(tags, ensure_ascii=False),
        "summary": str(chunk.get("summary", "") or ""),
        "source_type": str(chunk.get("source_type", "") or ""),
        "source_label": str(chunk.get("source_label", "") or ""),
        "page_number": metadata_int_value(chunk.get("page_number", -1)),
        "section_title": str(chunk.get("section_title", "") or ""),
        "code_symbol": str(chunk.get("code_symbol", "") or ""),
        "start_line": metadata_int_value(chunk.get("start_line", -1)),
        "end_line": metadata_int_value(chunk.get("end_line", -1)),
    }


def metadata_display_value(value):
    if value in [None, "", -1]:
        return ""
    return value


def chroma_result_to_record(doc, metadata, distance=None):
    metadata = metadata or {}
    tags = []

    try:
        loaded_tags = json.loads(metadata.get("tags_json", "[]"))
        if isinstance(loaded_tags, list):
            tags = normalize_list(loaded_tags)
    except Exception:
        tags = []

    if not tags:
        tags = normalize_list(metadata.get("tags_text", ""))

    record = {
        "entry_id": metadata.get("entry_id", ""),
        "chunk_index": metadata_display_value(metadata.get("chunk_index", "")),
        "original_filename": metadata.get("original_filename", ""),
        "doc_type": metadata.get("doc_type", "其他"),
        "difficulty": metadata.get("difficulty", "中等"),
        "tags": tags,
        "summary": metadata.get("summary", ""),
        "text": doc or "",
        "source_type": metadata.get("source_type", ""),
        "source_label": metadata.get("source_label", ""),
        "page_number": metadata_display_value(metadata.get("page_number", "")),
        "section_title": metadata.get("section_title", ""),
        "code_symbol": metadata.get("code_symbol", ""),
        "start_line": metadata_display_value(metadata.get("start_line", "")),
        "end_line": metadata_display_value(metadata.get("end_line", "")),
        "_chroma_distance": distance if distance is not None else "",
    }

    return record


def remove_vectors_for_entry(entry_id: str):
    entry_id = (entry_id or "").strip()

    if not entry_id:
        return 0

    removed_count = 0

    try:
        collection = get_chroma_collection()
        result = collection.get(where={"entry_id": entry_id})
        ids = result.get("ids", []) if isinstance(result, dict) else []

        if ids:
            collection.delete(ids=ids)
            removed_count += len(ids)
    except Exception:
        pass

    if not VECTOR_FILE.exists():
        return removed_count

    kept_lines = []
    removed_jsonl_count = 0

    with VECTOR_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            raw_line = line.rstrip("\n")
            if not raw_line.strip():
                continue

            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError:
                kept_lines.append(raw_line)
                continue

            if record.get("entry_id") == entry_id:
                removed_jsonl_count += 1
            else:
                kept_lines.append(raw_line)

    with VECTOR_FILE.open("w", encoding="utf-8") as f:
        for line in kept_lines:
            f.write(line + "\n")

    return removed_count if removed_count else removed_jsonl_count


def append_entry_to_embedding_index(entry, max_chunks_per_doc=12):
    ensure_dirs()

    entry_id = str(entry.get("id", "")).strip()
    if not entry_id:
        raise ValueError("资料缺少 ID，无法写入语义索引。")

    remove_vectors_for_entry(entry_id)

    structured_chunks = build_structured_chunks(entry, max_chunks_per_doc=max_chunks_per_doc)

    if not structured_chunks:
        return 0

    collection = get_chroma_collection()
    ids = []
    documents = []
    embeddings = []
    metadatas = []

    for structured_chunk in structured_chunks:
        text = structured_chunk.get("text", "")
        embedding = call_ollama_embed(text)
        ids.append(chroma_id_for_chunk(entry_id, structured_chunk.get("chunk_index", len(ids))))
        documents.append(text)
        embeddings.append(embedding)
        metadatas.append(chunk_to_chroma_metadata(structured_chunk))

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return len(ids)


def index_entry_with_message(entry):
    try:
        chunk_count = append_entry_to_embedding_index(entry)
        return f"已自动写入语义索引，共 {chunk_count} 个 chunk。"
    except Exception as e:
        return (
            f"自动写入语义索引失败：{e}。"
            "资料总结已保存，但语义搜索/RAG 可能暂时搜不到它；可稍后重建索引。"
        )


def rebuild_embedding_index():
    entries = load_library_entries()

    if not entries:
        return "目前知识库里还没有资料，无法构建语义索引。"

    ensure_dirs()

    total_chunks = 0
    indexed_docs = 0
    max_chunks_per_doc = 12

    try:
        collection = reset_chroma_collection()

        for entry in entries:
            entry_id = entry.get("id", "")
            if not entry_id:
                continue

            structured_chunks = build_structured_chunks(entry, max_chunks_per_doc=max_chunks_per_doc)

            if not structured_chunks:
                continue

            ids = []
            documents = []
            embeddings = []
            metadatas = []

            for structured_chunk in structured_chunks:
                text = structured_chunk.get("text", "")
                embedding = call_ollama_embed(text)
                ids.append(chroma_id_for_chunk(entry_id, structured_chunk.get("chunk_index", len(ids))))
                documents.append(text)
                embeddings.append(embedding)
                metadatas.append(chunk_to_chroma_metadata(structured_chunk))

            if ids:
                collection.add(
                    ids=ids,
                    documents=documents,
                    embeddings=embeddings,
                    metadatas=metadatas,
                )
                indexed_docs += 1
                total_chunks += len(ids)

    except Exception as e:
        return (
            f"构建语义索引失败：{e}\n\n"
            "请先确认已经下载 embedding 模型：\n"
            "ollama pull bge-m3\n\n"
            "并确认 Ollama 正在运行：\n"
            "ollama list"
        )

    return (
        "语义索引构建完成。\n\n"
        "- 向量库：Chroma\n"
        f"- 已索引资料数：{indexed_docs}\n"
        f"- 已生成文本块数：{total_chunks}\n"
        f"- Chroma 存储目录：{CHROMA_DIR}\n"
        f"- Collection：{CHROMA_COLLECTION_NAME}\n\n"
        "之后可以在「智能检索 / 问答」里用自然语言提问式搜索。"
    )


def load_embedding_records():
    if not VECTOR_FILE.exists():
        return []

    records = []

    with VECTOR_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            if isinstance(record.get("embedding"), list):
                records.append(record)

    return records

#语义搜索函数，输入自然语言查询，返回与知识库中资料的语义相似度排序结果
def semantic_search_library(query: str, top_k: int = 5):
    query = (query or "").strip()

    if not query:
        return "请输入语义搜索问题，例如：怎么降低大模型微调显存？"

    records = load_embedding_records()

    if not records:
        return (
            "还没有语义索引。请先在「智能检索 / 问答」里点击「重建 Chroma 向量索引」。\n\n"
            "如果还没有下载 embedding 模型，请先在终端执行：\n"
            "`ollama pull bge-m3`"
        )

    try:
        query_embedding = call_ollama_embed(query)
    except Exception as e:
        return f"生成查询 embedding 失败：{e}"

    try:
        top_k = int(top_k)
    except (TypeError, ValueError):
        top_k = 5

    scored_records = []

    for record in records:
        score = cosine_similarity(query_embedding, record.get("embedding", []))
        scored_records.append((score, record))

    scored_records.sort(key=lambda item: item[0], reverse=True)
    top_results = scored_records[:top_k]

    lines = []
    lines.append("# 语义搜索结果")
    lines.append("")
    lines.append(f"查询：{query}")
    lines.append("")
    lines.append("说明：分数越高，表示语义越相近。")
    lines.append("")

    for rank, (score, record) in enumerate(top_results, start=1):
        tags_text = "、".join(normalize_list(record.get("tags", []))) or "无"
        chunk_text_preview = record.get("text", "").replace("\n", " ").strip()
        source_label = get_record_source_label(record)
        page_number = record.get("page_number", "")
        section_title = str(record.get("section_title", "") or "").strip()
        code_symbol = str(record.get("code_symbol", "") or "").strip()
        start_line = record.get("start_line")
        end_line = record.get("end_line")

        if len(chunk_text_preview) > 700:
            chunk_text_preview = chunk_text_preview[:700] + "..."

        lines.append(f"## {rank}. {record.get('original_filename', '未知文件')}")
        lines.append(f"- 资料 ID：`{record.get('entry_id', '')}`")
        lines.append(f"- 来源位置：{source_label}")
        if page_number not in [None, ""]:
            lines.append(f"- 页码：{page_number}")
        if section_title:
            lines.append(f"- 标题：{section_title}")
        if code_symbol:
            lines.append(f"- 代码符号：{code_symbol}")
        if start_line and end_line:
            lines.append(f"- 行号：{start_line}-{end_line}")
        elif start_line:
            lines.append(f"- 行号：{start_line}")
        lines.append(f"- 相似度：{score:.4f}")
        lines.append(f"- 资料类型：{record.get('doc_type', '其他')}")
        lines.append(f"- 难度：{record.get('difficulty', '中等')}")
        lines.append(f"- 标签：{tags_text}")
        lines.append("")
        lines.append("**匹配片段：**")
        lines.append("")
        lines.append(chunk_text_preview)
        lines.append("")
        lines.append("---")
        lines.append("")

    return "\n".join(lines)


# =========================
# RAG 问答：基于语义检索结果生成回答
# =========================

def retrieve_top_chunks(query: str, top_k: int = 5):
    query = (query or "").strip()

    if not query:
        raise ValueError("问题不能为空。")

    records = load_embedding_records()

    if not records:
        raise ValueError("还没有语义索引，请先在「智能检索 / 问答」里点击「重建 Chroma 向量索引」。")

    query_embedding = call_ollama_embed(query)

    scored_records = []

    for record in records:
        score = cosine_similarity(query_embedding, record.get("embedding", []))
        scored_records.append((score, record))

    scored_records.sort(key=lambda item: item[0], reverse=True)

    try:
        top_k = int(top_k)
    except (TypeError, ValueError):
        top_k = 5

    return scored_records[:top_k]


def simple_query_keywords(query: str):
    query = query or ""
    terms = re.findall(r"[\u4e00-\u9fff]+|[A-Za-z][A-Za-z0-9_+.-]*|\d+", query)
    return terms


def is_mhc_query(query: str):
    return "mhc" in str(query or "").lower()


def mhc_rewrite_fallback():
    keywords = [
        "mHC",
        "Manifold-Constrained Hyper-Connections",
        "Hyper-Connections",
        "residual connection",
        "Birkhoff polytope",
        "Sinkhorn-Knopp",
        "Transformer",
        "reproduction",
        "implementation",
        "experiment setup",
    ]
    expanded_query = (
        "mHC Manifold-Constrained Hyper-Connections Hyper-Connections residual connection "
        "Birkhoff polytope Sinkhorn-Knopp Transformer architecture reproduction implementation "
        "experiment setup appendix code training configuration"
    )
    return expanded_query, keywords


def rewrite_query_for_retrieval(query: str):
    query = (query or "").strip()

    if not query:
        return {
            "expanded_query": "",
            "keywords": [],
            "notes": "",
        }

    prompt = f"""
你是本地知识库检索查询改写器。请把用户问题改写成更适合 embedding 检索、关键词检索和 metadata 检索的中英混合查询表达。

你必须只输出一个 JSON 对象。
不要输出 Markdown。
不要输出代码块。
不要输出解释文字。
不要在 JSON 前后添加任何内容。

JSON 格式必须严格如下：
{{
  "expanded_query": "适合检索的中英混合查询表达",
  "keywords": ["关键词1", "关键词2"],
  "notes": "一句话说明改写思路"
}}

要求：
1. expanded_query 要保留用户原意，补充同义词、英文术语、缩写、相关技术词，控制在 300 字以内。
2. keywords 必须是 JSON 数组，控制在 5-15 个，包含中文关键词和英文术语。
3. notes 只写一句话。
4. 不要编造用户没有问到的具体文件名。
5. 如果用户问题涉及 mHC 或复现 mHC，expanded_query 应包含类似：mHC, Manifold-Constrained Hyper-Connections, Hyper-Connections, residual connection, Birkhoff polytope, Sinkhorn-Knopp, Transformer architecture, reproduction, implementation, experiment setup, code, training configuration, appendix。
6. 如果用户问题涉及减少大模型微调显存，expanded_query 应包含类似：LoRA, QLoRA, PEFT, gradient checkpointing, bf16, 8-bit optimizer, GPU memory, VRAM, fine-tuning, batch size, gradient accumulation。

用户问题：
{query}
"""

    try:
        model_output = call_ollama(prompt)
        data = extract_json_object(model_output)

        if data:
            expanded_query = str(data.get("expanded_query", "")).strip()
            keywords = normalize_list(data.get("keywords", []))
            notes = str(data.get("notes", "")).strip()

            if is_mhc_query(query):
                mhc_expanded_query, mhc_keywords = mhc_rewrite_fallback()
                keywords = normalize_list(keywords + mhc_keywords)
                if "mhc" not in expanded_query.lower():
                    expanded_query = f"{expanded_query} {mhc_expanded_query}".strip()

            keywords = keywords[:15]

            if not expanded_query:
                expanded_query = " ".join([query] + keywords).strip()

            return {
                "expanded_query": expanded_query[:300],
                "keywords": keywords,
                "notes": notes or "已根据问题扩展相关中英术语。",
            }
    except Exception:
        if is_mhc_query(query):
            expanded_query, keywords = mhc_rewrite_fallback()
            return {
                "expanded_query": expanded_query,
                "keywords": keywords,
                "notes": "查询改写失败，已使用 mHC 规则扩展检索词。",
            }

        return {
            "expanded_query": query,
            "keywords": simple_query_keywords(query),
            "notes": "查询改写失败，使用原问题检索。",
        }

    if is_mhc_query(query):
        expanded_query, keywords = mhc_rewrite_fallback()
        return {
            "expanded_query": expanded_query,
            "keywords": keywords,
            "notes": "查询改写失败，已使用 mHC 规则扩展检索词。",
        }

    return {
        "expanded_query": query,
        "keywords": simple_query_keywords(query),
        "notes": "查询改写失败，使用原问题检索。",
    }


def normalize_search_text(text: str):
    text = str(text or "").lower()
    text = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9_+.#:/-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def expand_terms_with_aliases(terms):
    expanded = []
    seen = set()

    for term in terms:
        term = str(term).strip()
        if not term:
            continue

        candidates = [term]

        if term in TERM_ALIASES:
            candidates.extend(TERM_ALIASES[term])

        lower_term = term.lower()
        for key, aliases in TERM_ALIASES.items():
            lower_key = key.lower()
            if lower_key == lower_term or lower_key in lower_term:
                candidates.append(key)
                candidates.extend(aliases)

        for item in candidates:
            item = str(item).strip()
            if not item:
                continue
            key = item.lower()
            if key not in seen:
                seen.add(key)
                expanded.append(item)

    return expanded


def expand_query_with_aliases(query: str, terms):
    alias_terms = expand_terms_with_aliases(terms)
    alias_text = " ".join(alias_terms)
    query = (query or "").strip()

    if alias_text:
        return f"{query}\n相关术语扩展：{alias_text}"

    return query


def extract_query_terms(query: str, extra_keywords=None):
    raw_terms = []
    raw_terms.extend(simple_query_keywords(query))
    query_text = str(query or "")

    for alias_key in TERM_ALIASES:
        if alias_key.lower() in query_text.lower():
            raw_terms.append(alias_key)

    for keyword in extra_keywords or []:
        keyword = str(keyword or "").strip()
        if not keyword:
            continue
        raw_terms.append(keyword)
        raw_terms.extend(simple_query_keywords(keyword))
        for alias_key in TERM_ALIASES:
            if alias_key.lower() in keyword.lower():
                raw_terms.append(alias_key)

    terms = []
    seen = set()

    for term in raw_terms:
        normalized = normalize_search_text(term)
        if not normalized:
            continue
        if re.fullmatch(r"[a-z0-9_+.#:/-]+", normalized) and len(normalized) < 2:
            continue
        if normalized not in seen:
            seen.add(normalized)
            terms.append(normalized)

    expanded_terms = expand_terms_with_aliases(terms)
    final_terms = []
    final_seen = set()

    for term in expanded_terms:
        key = str(term).lower()
        if key not in final_seen:
            final_seen.add(key)
            final_terms.append(term)

    return final_terms[:30]


def build_record_search_text(record):
    tags_text = " ".join(normalize_list(record.get("tags", [])))
    parts = [
        record.get("original_filename", ""),
        get_record_source_label(record),
        record.get("doc_type", ""),
        record.get("difficulty", ""),
        tags_text,
        record.get("summary", ""),
        record.get("text", ""),
        record.get("section_title", ""),
        record.get("code_symbol", ""),
    ]
    return normalize_search_text(" ".join(str(part or "") for part in parts))


def keyword_match_score(query_terms, record_text):
    if not query_terms:
        return 0.0

    record_text = normalize_search_text(record_text)
    hit_count = sum(1 for term in query_terms if term and term in record_text)
    return min(1.0, hit_count / len(query_terms))


def metadata_match_score(query_terms, record):
    if not query_terms:
        return 0.0

    metadata_parts = [
        record.get("original_filename", ""),
        get_record_source_label(record),
        record.get("doc_type", ""),
        record.get("difficulty", ""),
        " ".join(normalize_list(record.get("tags", []))),
        record.get("section_title", ""),
        record.get("code_symbol", ""),
    ]
    metadata_text = normalize_search_text(" ".join(str(part or "") for part in metadata_parts))
    hit_count = sum(1 for term in query_terms if term and term in metadata_text)
    return min(1.0, hit_count / len(query_terms))


def query_chroma_candidates(query_embedding, n_results: int):
    try:
        collection = get_chroma_collection()
        if collection.count() <= 0:
            return []

        result = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as e:
        raise RuntimeError(f"Chroma 查询失败，请先在「智能检索 / 问答」里重建 Chroma 向量索引：{e}") from e

    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    records = []

    for index, doc in enumerate(documents):
        metadata = metadatas[index] if index < len(metadatas) else {}
        distance = distances[index] if index < len(distances) else None
        records.append(chroma_result_to_record(doc, metadata, distance))

    return records


def retrieve_top_chunks_hybrid(query: str, top_k: int = 5, use_query_rewrite: bool = True, candidate_k: int | None = None):
    query = (query or "").strip()

    if not query:
        raise ValueError("问题不能为空。")

    try:
        top_k = int(top_k)
    except (TypeError, ValueError):
        top_k = 5

    if candidate_k is None:
        candidate_k = top_k

    try:
        candidate_k = int(candidate_k)
    except (TypeError, ValueError):
        candidate_k = top_k

    candidate_k = max(candidate_k, top_k)

    if use_query_rewrite:
        rewrite_info = rewrite_query_for_retrieval(query)
        base_retrieval_query = str(rewrite_info.get("expanded_query", "") or query).strip()
        query_terms = extract_query_terms(query, rewrite_info.get("keywords", []))
    else:
        rewrite_info = {
            "expanded_query": query,
            "keywords": [],
            "notes": "未启用查询改写",
        }
        base_retrieval_query = query
        query_terms = extract_query_terms(query)

    retrieval_query = expand_query_with_aliases(base_retrieval_query, query_terms)
    term_aliases_used = retrieval_query != base_retrieval_query

    try:
        query_embedding = call_ollama_embed(retrieval_query)
    except Exception:
        if retrieval_query != query:
            retrieval_query = query
            query_embedding = call_ollama_embed(query)
        else:
            raise

    records = query_chroma_candidates(query_embedding, candidate_k)

    if not records:
        raise ValueError("Chroma 中还没有语义索引记录，请先点击「重建 Chroma 向量索引」。")

    scored_records = []

    for record in records:
        distance = record.get("_chroma_distance", "")
        try:
            semantic_score = 1 / (1 + float(distance))
        except (TypeError, ValueError):
            semantic_score = 0.0

        record_text = build_record_search_text(record)
        keyword_score = keyword_match_score(query_terms, record_text)
        metadata_score = metadata_match_score(query_terms, record)
        final_score = 0.75 * semantic_score + 0.15 * keyword_score + 0.10 * metadata_score

        enriched_record = dict(record)
        enriched_record["_semantic_score"] = semantic_score
        enriched_record["_keyword_score"] = keyword_score
        enriched_record["_metadata_score"] = metadata_score
        enriched_record["_final_score"] = final_score
        enriched_record["_expanded_query"] = retrieval_query
        enriched_record["_rewrite_notes"] = rewrite_info.get("notes", "")
        enriched_record["_query_terms"] = query_terms
        enriched_record["_term_aliases_used"] = term_aliases_used

        scored_records.append((final_score, enriched_record))

    scored_records.sort(key=lambda item: item[0], reverse=True)

    return scored_records[:candidate_k]


def truncate_for_rerank(text: str, max_chars: int = 900):
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n……后面内容已截断。"


def build_rerank_prompt(query: str, candidates):
    candidate_blocks = []

    for index, (score, record) in enumerate(candidates, start=1):
        tags_text = "、".join(normalize_list(record.get("tags", [])))
        source_label = get_record_source_label(record)
        chunk_text = truncate_for_rerank(record.get("text", ""))

        candidate_blocks.append(f"""
[候选{index}]
index：{index}
文件名：{record.get("original_filename", "未知文件")}
来源位置：{source_label}
标签：{tags_text}
原 hybrid 分数：{score:.4f}
片段内容：
{chunk_text}
""")

    candidates_text = "\n\n".join(candidate_blocks)

    return f"""
你是 AI-Keeper 的本地 reranker。请只根据候选片段内容和用户问题判断相关性，不要补充外部知识。

请只输出 JSON 对象，不要输出 Markdown，不要输出代码块，不要输出额外解释。

JSON 格式必须如下：
{{
  "results": [
    {{
      "index": 1,
      "score": 5,
      "reason": "为什么这个片段能回答问题"
    }},
    {{
      "index": 2,
      "score": 2,
      "reason": "为什么相关性较低"
    }}
  ]
}}

score 规则：
- 5：直接回答用户问题，信息非常相关
- 4：高度相关，可以支持回答
- 3：部分相关，有一些辅助信息
- 2：弱相关，只是主题相近
- 1：基本无关

用户问题：
{query}

候选片段：
{candidates_text}
"""


def parse_rerank_output(model_output: str, candidate_count: int):
    data = extract_json_object(model_output)

    if not data:
        raw = (model_output or "").strip()
        start = raw.find("[")
        end = raw.rfind("]")
        if start != -1 and end != -1 and end > start:
            data = extract_json_object('{"results": ' + raw[start : end + 1] + "}")

    results = []

    if isinstance(data, dict):
        raw_results = data.get("results", [])
        if isinstance(raw_results, list):
            results = raw_results
    elif isinstance(data, list):
        results = data

    parsed = {}

    for item in results:
        if not isinstance(item, dict):
            continue

        try:
            index = int(item.get("index", 0))
        except (TypeError, ValueError):
            continue

        if index < 1 or index > candidate_count:
            continue

        try:
            score = int(float(item.get("score", 1)))
        except (TypeError, ValueError):
            score = 1

        score = max(1, min(5, score))
        reason = str(item.get("reason", "")).strip() or "reranker 未提供理由。"
        parsed[index] = {
            "score": score,
            "reason": reason,
        }

    return parsed


def fallback_rerank_results(retrieved_results, final_top_k: int, reason: str):
    fallback_results = []

    for score, record in retrieved_results[:final_top_k]:
        copied_record = dict(record)
        copied_record["_rerank_score"] = ""
        copied_record["_rerank_reason"] = reason
        copied_record["_before_rerank_score"] = score
        copied_record["_final_score"] = copied_record.get("_final_score", score)
        fallback_results.append((score, copied_record))

    return fallback_results


def rerank_retrieved_results(query: str, retrieved_results, final_top_k: int = 5):
    if not retrieved_results:
        return []

    try:
        final_top_k = int(final_top_k)
    except (TypeError, ValueError):
        final_top_k = RERANK_FINAL_K_DEFAULT

    try:
        rerank_prompt = build_rerank_prompt(query, retrieved_results)
        model_output = call_ollama(rerank_prompt)
        rerank_scores = parse_rerank_output(model_output, len(retrieved_results))

        if not rerank_scores:
            return fallback_rerank_results(
                retrieved_results,
                final_top_k,
                "reranker 失败，保留原始排序",
            )

        reranked_results = []

        for index, (original_score, record) in enumerate(retrieved_results, start=1):
            rerank_info = rerank_scores.get(index, {})
            rerank_score_raw = rerank_info.get("score", 1)
            rerank_score = rerank_score_raw / 5.0
            final_score = 0.6 * original_score + 0.4 * rerank_score

            copied_record = dict(record)
            copied_record["_rerank_score"] = rerank_score
            copied_record["_rerank_reason"] = rerank_info.get("reason", "reranker 未提供理由。")
            copied_record["_before_rerank_score"] = original_score
            copied_record["_final_score"] = final_score
            reranked_results.append((final_score, copied_record))

        reranked_results.sort(key=lambda item: item[0], reverse=True)
        return reranked_results[:final_top_k]

    except Exception:
        return fallback_rerank_results(
            retrieved_results,
            final_top_k,
            "reranker 失败，保留原始排序",
        )


def build_rag_prompt(query: str, retrieved_results):
    source_blocks = []

    for index, (score, record) in enumerate(retrieved_results, start=1):
        source_text = record.get("text", "").strip()
        source_label = get_record_source_label(record)
        page_number = record.get("page_number", "")
        section_title = str(record.get("section_title", "") or "").strip()
        code_symbol = str(record.get("code_symbol", "") or "").strip()
        start_line = record.get("start_line")
        end_line = record.get("end_line")
        location_lines = [f"来源位置：{source_label}"]

        if page_number not in [None, ""]:
            location_lines.append(f"页码：{page_number}")
        if section_title:
            location_lines.append(f"标题：{section_title}")
        if code_symbol:
            location_lines.append(f"代码符号：{code_symbol}")
        if start_line and end_line:
            location_lines.append(f"行号：{start_line}-{end_line}")
        elif start_line:
            location_lines.append(f"行号：{start_line}")

        if len(source_text) > 1800:
            source_text = source_text[:1800] + "\n……后面内容已截断。"

        block = f"""
[来源{index}]
文件名：{record.get("original_filename", "未知文件")}
资料ID：{record.get("entry_id", "")}
{chr(10).join(location_lines)}
片段编号：{record.get("chunk_index", "")}
相似度：{score:.4f}
资料类型：{record.get("doc_type", "其他")}
难度：{record.get("difficulty", "中等")}
标签：{"、".join(normalize_list(record.get("tags", [])))}

片段内容：
{source_text}
"""
        source_blocks.append(block)

    sources_text = "\n\n".join(source_blocks)
#添加的RAG prompt,可以增加模型提供建议。
    prompt = f"""
你是 AI-Keeper 的本地 RAG 问答助手。

你只能根据下面提供的资料片段回答用户问题。
如果资料片段不足以回答，请明确说“知识库中没有足够信息”，不要编造。
当知识库中没有足够信息或没有搜索到对应资料时，除了说明没有足够信息，还要补充：
1. 建议用户补充哪些资料。
2. 下一步可以怎么做。
3. 可以从哪些方向重新提问。
回答要用中文，尽量清楚、分点说明。
回答中需要用 [来源1: 文件名 / 来源位置]、[来源2: 文件名 / 来源位置] 这样的形式标明依据。
例如：[来源1: train.py / 函数：tokenize_function]、[来源2: deepseek.pdf / 第 3 页]。

用户问题：
{query}

可用资料片段：
{sources_text}

请按照下面格式回答：

## 回答
基于资料片段回答用户问题。

## 依据
列出你主要参考了哪些来源，例如：
- [来源1: 文件名 / 来源位置]：说明它支持了回答中的哪一点
- [来源2: 文件名 / 来源位置]：说明它支持了回答中的哪一点

## 不确定或缺失的信息
如果资料里没有明确说明，请指出缺失了什么。

## 建议补充的资料
如果知识库中没有足够信息，请列出建议补充的资料类型、文件或内容方向。

## 下一步可以怎么做
如果知识库中没有足够信息，请给出用户接下来可以执行的 2-4 个具体动作。

## 可以重新提问的方向
如果知识库中没有足够信息，请给出 3-5 个更容易检索到资料的提问方向或关键词。
"""
    return prompt


def rag_answer(query: str, top_k: int = 5):
    query = (query or "").strip()

    if not query:
        return "请输入问题，例如：这个训练脚本是怎么降低显存占用的？"

    try:
        retrieved_results = retrieve_top_chunks(query, top_k)
    except Exception as e:
        return f"检索失败：{e}"

    if not retrieved_results:
        return "没有检索到相关资料。"

    rag_prompt = build_rag_prompt(query, retrieved_results)
    answer = call_ollama(rag_prompt)

    source_lines = []
    source_lines.append("")
    source_lines.append("---")
    source_lines.append("")
    source_lines.append("## 检索到的来源片段")
    source_lines.append("")

    for index, (score, record) in enumerate(retrieved_results, start=1):
        source_label = get_record_source_label(record)
        final_score = record.get("_final_score", "")
        score_label = (
            f"综合分数：{float(final_score):.4f}"
            if final_score != ""
            else f"相似度：{score:.4f}"
        )
        source_lines.append(
            f"- [来源{index}] `{record.get('original_filename', '未知文件')}` "
            f"/ {source_label} "
            f"/ 资料ID：`{record.get('entry_id', '')}` "
            f"/ chunk：{record.get('chunk_index', '')} "
            f"/ {score_label}"
        )

    return answer + "\n".join(source_lines)


def strip_embedding_from_results(retrieved_results):
    stripped_results = []

    for score, record in retrieved_results:
        stripped_results.append({
            "score": float(score),
            "entry_id": record.get("entry_id", ""),
            "chunk_index": record.get("chunk_index", ""),
            "original_filename": record.get("original_filename", ""),
            "doc_type": record.get("doc_type", "其他"),
            "difficulty": record.get("difficulty", "中等"),
            "tags": record.get("tags", []),
            "summary": record.get("summary", ""),
            "text": record.get("text", ""),
            "source_type": record.get("source_type", ""),
            "source_label": record.get("source_label", ""),
            "page_number": record.get("page_number", ""),
            "section_title": record.get("section_title", ""),
            "code_symbol": record.get("code_symbol", ""),
            "start_line": record.get("start_line", ""),
            "end_line": record.get("end_line", ""),
            "_semantic_score": record.get("_semantic_score", ""),
            "_keyword_score": record.get("_keyword_score", ""),
            "_metadata_score": record.get("_metadata_score", ""),
            "_final_score": record.get("_final_score", ""),
            "_expanded_query": record.get("_expanded_query", ""),
            "_rewrite_notes": record.get("_rewrite_notes", ""),
            "_query_terms": record.get("_query_terms", []),
            "_term_aliases_used": record.get("_term_aliases_used", False),
            "_rerank_score": record.get("_rerank_score", ""),
            "_rerank_reason": record.get("_rerank_reason", ""),
            "_before_rerank_score": record.get("_before_rerank_score", ""),
        })

    return stripped_results


def restore_cached_results(cached_results):
    restored_results = []

    for item in cached_results or []:
        score = float(item.get("score", 0.0))
        record = {
            "entry_id": item.get("entry_id", ""),
            "chunk_index": item.get("chunk_index", ""),
            "original_filename": item.get("original_filename", ""),
            "doc_type": item.get("doc_type", "其他"),
            "difficulty": item.get("difficulty", "中等"),
            "tags": item.get("tags", []),
            "summary": item.get("summary", ""),
            "text": item.get("text", ""),
            "source_type": item.get("source_type", ""),
            "source_label": item.get("source_label", ""),
            "page_number": item.get("page_number", ""),
            "section_title": item.get("section_title", ""),
            "code_symbol": item.get("code_symbol", ""),
            "start_line": item.get("start_line", ""),
            "end_line": item.get("end_line", ""),
            "_semantic_score": item.get("_semantic_score", ""),
            "_keyword_score": item.get("_keyword_score", ""),
            "_metadata_score": item.get("_metadata_score", ""),
            "_final_score": item.get("_final_score", ""),
            "_expanded_query": item.get("_expanded_query", ""),
            "_rewrite_notes": item.get("_rewrite_notes", ""),
            "_query_terms": item.get("_query_terms", []),
            "_term_aliases_used": item.get("_term_aliases_used", False),
            "_rerank_score": item.get("_rerank_score", ""),
            "_rerank_reason": item.get("_rerank_reason", ""),
            "_before_rerank_score": item.get("_before_rerank_score", ""),
        }
        restored_results.append((score, record))

    return restored_results


def format_retrieved_results(query: str, retrieved_results):
    lines = []
    lines.append("# 语义搜索结果")
    lines.append("")
    lines.append(f"查询：{query}")
    lines.append("")
    lines.append("说明：分数越高，表示语义越相近。")
    lines.append("")

    if not retrieved_results:
        lines.append("没有检索到相关资料。")
        return "\n".join(lines)

    first_record = retrieved_results[0][1]
    expanded_query = str(first_record.get("_expanded_query", "") or "").strip()
    rewrite_notes = str(first_record.get("_rewrite_notes", "") or "").strip()
    query_terms = first_record.get("_query_terms", [])
    term_aliases_used = bool(first_record.get("_term_aliases_used", False))
    reranker_used = (
        first_record.get("_rerank_score", "") != ""
        or bool(first_record.get("_rerank_reason", ""))
    )

    if expanded_query and expanded_query != (query or "").strip():
        lines.append(f"检索改写：{expanded_query}")
        lines.append("")
    if rewrite_notes:
        lines.append(f"改写说明：{rewrite_notes}")
        lines.append("")
    if query_terms:
        lines.append("检索关键词：")
        lines.append("、".join([str(term) for term in query_terms[:30]]))
        lines.append("")
    if term_aliases_used:
        lines.append("术语表增强：已启用")
        lines.append("")
    if reranker_used:
        lines.append("Reranker：已启用，先召回候选片段后再由本地模型重排序。")
        lines.append("")

    for rank, (score, record) in enumerate(retrieved_results, start=1):
        tags_text = "、".join(normalize_list(record.get("tags", []))) or "无"
        chunk_text_preview = record.get("text", "").replace("\n", " ").strip()
        source_label = get_record_source_label(record)
        final_score = record.get("_final_score", "")
        semantic_score = record.get("_semantic_score", "")
        keyword_score = record.get("_keyword_score", "")
        metadata_score = record.get("_metadata_score", "")
        rerank_score = record.get("_rerank_score", "")
        rerank_reason = str(record.get("_rerank_reason", "") or "").strip()
        before_rerank_score = record.get("_before_rerank_score", "")

        if len(chunk_text_preview) > 700:
            chunk_text_preview = chunk_text_preview[:700] + "..."

        lines.append(f"## {rank}. {record.get('original_filename', '未知文件')}")
        lines.append(f"- 资料 ID：`{record.get('entry_id', '')}`")
        lines.append(f"- 来源位置：{source_label}")
        if final_score != "":
            lines.append(f"- 综合分数：{float(final_score):.4f}")
            lines.append(f"- 语义分数：{float(semantic_score or 0.0):.4f}")
            lines.append(f"- 关键词分数：{float(keyword_score or 0.0):.4f}")
            lines.append(f"- Metadata 分数：{float(metadata_score or 0.0):.4f}")
            if rerank_score != "":
                lines.append(f"- Reranker 分数：{float(rerank_score):.4f}")
            if rerank_reason:
                lines.append(f"- Reranker 理由：{rerank_reason}")
            if before_rerank_score != "":
                lines.append(f"- 重排前分数：{float(before_rerank_score):.4f}")
        else:
            lines.append(f"- 相似度：{score:.4f}")
        lines.append(f"- 资料类型：{record.get('doc_type', '其他')}")
        lines.append(f"- 难度：{record.get('difficulty', '中等')}")
        lines.append(f"- 标签：{tags_text}")
        lines.append("")
        lines.append("**匹配片段：**")
        lines.append("")
        lines.append(chunk_text_preview)
        lines.append("")
        lines.append("---")
        lines.append("")

    return "\n".join(lines)


def smart_retrieve(query: str, top_k: int, use_query_rewrite: bool = True, use_reranker: bool = False):
    query = (query or "").strip()

    if not query:
        return "请输入问题，例如：这个训练脚本是怎么降低显存占用的？", None

    try:
        try:
            final_top_k = int(top_k)
        except (TypeError, ValueError):
            final_top_k = RERANK_FINAL_K_DEFAULT

        if use_reranker:
            candidate_k = max(final_top_k * 2, RERANK_CANDIDATE_K)
            retrieved_candidates = retrieve_top_chunks_hybrid(
                query,
                final_top_k,
                use_query_rewrite,
                candidate_k=candidate_k,
            )
            retrieved_results = rerank_retrieved_results(
                query,
                retrieved_candidates,
                final_top_k=final_top_k,
            )
        else:
            retrieved_results = retrieve_top_chunks_hybrid(
                query,
                final_top_k,
                use_query_rewrite,
                candidate_k=final_top_k,
            )
    except Exception as e:
        return f"检索失败：{e}", None

    markdown = format_retrieved_results(query, retrieved_results)

    try:
        cached_top_k = int(top_k)
    except (TypeError, ValueError):
        cached_top_k = 5

    cached_state = {
        "query": query,
        "top_k": cached_top_k,
        "use_query_rewrite": bool(use_query_rewrite),
        "use_reranker": bool(use_reranker),
        "results": strip_embedding_from_results(retrieved_results),
    }

    return markdown, cached_state


def answer_from_cached_results(query: str, cached_state):
    query = (query or "").strip()

    if not query:
        return "请输入问题，例如：这个训练脚本是怎么降低显存占用的？"

    if not cached_state or not cached_state.get("results"):
        return "请先点击‘检索资料片段’，再生成回答。"

    if cached_state.get("query", "") != query:
        return "当前问题和缓存检索问题不一致，请先重新检索资料片段。"

    retrieved_results = restore_cached_results(cached_state.get("results", []))

    if not retrieved_results:
        return "当前缓存里没有可用的检索结果，请先重新检索资料片段。"

    rag_prompt = build_rag_prompt(query, retrieved_results)
    answer = call_ollama(rag_prompt)

    source_lines = []
    source_lines.append("")
    source_lines.append("---")
    source_lines.append("")
    source_lines.append("## 检索到的来源片段")
    source_lines.append("")

    for index, (score, record) in enumerate(retrieved_results, start=1):
        source_label = get_record_source_label(record)
        final_score = record.get("_final_score", "")
        score_label = (
            f"综合分数：{float(final_score):.4f}"
            if final_score != ""
            else f"相似度：{score:.4f}"
        )
        rerank_score = record.get("_rerank_score", "")
        rerank_text = (
            f" / rerank：{float(rerank_score):.4f}"
            if rerank_score != ""
            else ""
        )
        source_lines.append(
            f"- [来源{index}] `{record.get('original_filename', '未知文件')}` "
            f"/ {source_label} "
            f"/ 资料ID：`{record.get('entry_id', '')}` "
            f"/ chunk：{record.get('chunk_index', '')} "
            f"/ {score_label}"
            f"{rerank_text}"
        )

    return answer + "\n".join(source_lines)

# =========================
# 删除与孤儿文件处理
# =========================

def delete_entry(entry_id: str, delete_file: bool):
    entries = load_library_entries()
    entry_id = (entry_id or "").strip()

    if not entry_id:
        return "请输入要删除的资料 ID。", show_library()

    if not entries:
        return "目前知识库里还没有资料。", show_library()

    remaining_entries = []
    deleted_entries = []

    for entry in entries:
        if entry.get("id") == entry_id:
            deleted_entries.append(entry)
        else:
            remaining_entries.append(entry)

    if not deleted_entries:
        return f"没有找到 ID 为「{entry_id}」的资料。", show_library()

    save_library_entries(remaining_entries)

    messages = [f"已删除 {len(deleted_entries)} 条资料记录。", f"删除的资料 ID：{entry_id}"]
    removed_vector_count = 0

    for entry in deleted_entries:
        try:
            removed_vector_count += remove_vectors_for_entry(entry.get("id", ""))
        except Exception as e:
            messages.append(f"同步删除语义索引时出错：{e}")

    if delete_file:
        files_dir_resolved = FILES_DIR.resolve()

        for entry in deleted_entries:
            saved_path = entry.get("saved_path", "")
            if not saved_path:
                messages.append("这条记录没有保存文件路径。")
                continue

            path = Path(saved_path).resolve()

            try:
                if path.exists() and path.is_file() and path.is_relative_to(files_dir_resolved):
                    path.unlink()
                    messages.append(f"已删除本地文件：{path.name}")
                elif path.exists():
                    messages.append(f"安全起见，未删除项目目录外的文件：{path}")
                else:
                    messages.append(f"本地文件已不存在：{path}")
            except Exception as e:
                messages.append(f"删除文件时出错：{e}")
    else:
        messages.append("只删除了知识库记录，保留了本地文件。")

    messages.append(f"已同步删除语义索引 chunk：{removed_vector_count} 个。")

    return "\n".join(messages), show_library()


def get_registered_file_paths():
    entries = load_library_entries()
    registered_paths = set()

    for entry in entries:
        saved_path = entry.get("saved_path", "")
        if saved_path:
            try:
                registered_paths.add(str(Path(saved_path).resolve()))
            except Exception:
                pass

    return registered_paths


def list_orphan_files():
    ensure_dirs()
    registered_paths = get_registered_file_paths()
    orphan_files = []

    for path in FILES_DIR.iterdir():
        if not path.is_file():
            continue
        if str(path.resolve()) not in registered_paths:
            orphan_files.append(path)

    if not orphan_files:
        return "没有发现孤儿文件。"

    lines = [
        "# 孤儿文件",
        "",
        "这些文件还在 data/files/ 里，但知识库记录里已经找不到它们。通常是删除资料时没有勾选‘同时删除保存的原文件’留下的。你可以复制文件名，选择重新总结并入库，或直接删除孤儿文件释放空间。",
        "",
    ]

    for i, path in enumerate(orphan_files, start=1):
        size_kb = path.stat().st_size / 1024
        lines.append(f"## {i}. `{path.name}`")
        lines.append(f"- 大小：{size_kb:.1f} KB")
        lines.append(f"- 路径：`{path}`")
        lines.append("")

    return "\n".join(lines)


def restore_orphan_file(filename: str):
    ensure_dirs()
    filename = (filename or "").strip()

    if not filename:
        return "请输入要处理的孤儿文件名。", show_library()

    files_dir_resolved = FILES_DIR.resolve()
    target_path = (FILES_DIR / filename).resolve()

    if not target_path.is_relative_to(files_dir_resolved):
        return "文件名不安全，不能处理 data/files/ 目录外的文件。", show_library()

    if not target_path.exists() or not target_path.is_file():
        return f"没有在 data/files/ 里找到文件：{filename}", show_library()

    registered_paths = get_registered_file_paths()

    if str(target_path.resolve()) in registered_paths:
        return "这个文件已经在知识库记录里，不需要恢复。", show_library()

    text, error = read_text_file(str(target_path))

    if error:
        return error, show_library()

    prompt = build_summary_prompt(text)
    model_output = call_ollama(prompt)

    if not model_output.strip():
        return "模型没有返回内容。", show_library()

    summary_data = parse_summary_json(model_output)
    entry = save_existing_file_entry(str(target_path), summary_data, model_output)
    index_message = index_entry_with_message(entry)

    message = f"""
已重新总结并加入知识库。

新资料 ID：{entry["id"]}
文件名：{filename}
路径：{target_path}
语义索引：{index_message}

说明：这条资料现在已经重新进入知识库，可用于查看、语义搜索和 RAG 问答。
"""

    return message, show_library()


def delete_orphan_file(filename: str):
    ensure_dirs()
    filename = (filename or "").strip()

    if not filename:
        return "请输入要删除的孤儿文件名。", list_orphan_files()

    files_dir_resolved = FILES_DIR.resolve()
    target_path = (FILES_DIR / filename).resolve()

    if not target_path.is_relative_to(files_dir_resolved):
        return "文件名不安全，不能删除 data/files/ 目录外的文件。", list_orphan_files()

    if not target_path.exists() or not target_path.is_file():
        return f"没有在 data/files/ 里找到文件：{filename}", list_orphan_files()

    registered_paths = get_registered_file_paths()

    if str(target_path) in registered_paths:
        return "这个文件仍然有知识库记录，不能作为孤儿文件删除。", list_orphan_files()

    try:
        target_path.unlink()
    except Exception as e:
        return f"删除孤儿文件失败：{e}", list_orphan_files()

    return f"已删除孤儿文件：{target_path.name}", list_orphan_files()


# =========================
# 查看详情
# =========================

def view_entry_detail(entry_id: str, show_original: bool):
    entries = load_library_entries()
    entry_id = (entry_id or "").strip()

    if not entry_id:
        return "请输入要查看的资料 ID。", "", ""

    if not entries:
        return "目前知识库里还没有资料。", "", ""

    target_entry = None
    for entry in entries:
        if entry.get("id") == entry_id:
            target_entry = entry
            break

    if target_entry is None:
        return f"没有找到 ID 为「{entry_id}」的资料。", "", ""

    original_filename = target_entry.get("original_filename", "未知文件")
    created_at = target_entry.get("created_at", "")
    model = target_entry.get("model", "")
    saved_path = target_entry.get("saved_path", "")

    path_exists = False
    original_text = ""

    if saved_path:
        path = Path(saved_path)
        path_exists = path.exists()

        if show_original:
            if path_exists:
                original_text, error = read_text_file(str(path))
                if error:
                    original_text = error
                max_chars = 12000
                if len(original_text) > max_chars:
                    original_text = original_text[:max_chars] + "\n\n……后面内容较长，已省略。"
            else:
                original_text = "原文件不存在。可能已经被删除。"
        else:
            original_text = "你没有勾选显示原文件内容。"

    info_lines = [
        "# 资料详情",
        "",
        f"- ID：`{entry_id}`",
        f"- 原文件名：{original_filename}",
        f"- 保存时间：{created_at}",
        f"- 使用模型：{model}",
        f"- 保存路径：`{saved_path}`",
        f"- 原文件是否存在：{'是' if path_exists else '否'}",
    ]

    summary_markdown = format_entry_full(target_entry)
    return "\n".join(info_lines), summary_markdown, original_text


# =========================
# Gradio 页面
# =========================

with gr.Blocks(title="AI-Keeper") as demo:
    gr.Markdown("# AI-Keeper：本地 AI 知识库助手")
    gr.Markdown("上传、导入和检索本地学习资料，所有总结与向量索引都保存在当前项目目录。")

    with gr.Tab("上传并总结"):
        gr.Markdown("上传本地 txt / md / py / pdf 文件，系统会调用本地模型生成结构化总结，并自动写入知识库和向量索引。")
        file_input = gr.File(
            label="上传一个 txt / md / py / pdf 文件",
            file_types=[".txt", ".md", ".py", ".pdf"],
            type="filepath",
        )
        summarize_button = gr.Button("上传、总结并入库")
        output = gr.Textbox(label="结构化总结结果", lines=25)
        summarize_button.click(fn=summarize_and_save, inputs=file_input, outputs=output)

    with gr.Tab("外部资料导入"):
        gr.Markdown(
            "支持 PDF 链接和 GitHub README / Markdown 链接导入。"
            "导入后会自动总结、保存、切分并写入向量索引。"
            "当前不支持普通网页正文提取。"
        )
        gr.Markdown("如果 RAG 提示资料不足，可以先导入相关论文 PDF 或 GitHub README，再重新提问。")

        import_type = gr.Radio(
            choices=["PDF 链接", "GitHub README / Markdown"],
            value="PDF 链接",
            label="导入类型",
        )

        external_url_input = gr.Textbox(
            label="外部资料链接",
            placeholder="PDF 示例：https://arxiv.org/pdf/2512.24880v2.pdf；GitHub 示例：https://github.com/huggingface/peft",
        )

        external_filename_input = gr.Textbox(
            label="可选：保存文件名",
            placeholder="例如：mhc_paper.pdf 或 peft_README.md，不填则自动生成",
        )

        external_import_button = gr.Button("导入外部资料")
        external_import_output = gr.Textbox(label="导入与总结结果", lines=25)

        external_import_button.click(
            fn=import_external_resource,
            inputs=[import_type, external_url_input, external_filename_input],
            outputs=external_import_output,
        )

    with gr.Tab("智能检索 / 问答"):
        gr.Markdown(
            "先检索资料片段，再基于当前检索结果生成 RAG 回答。"
            "启用查询改写、术语增强和 reranker 会更准，但会更慢。"
            "当前语义索引使用 Chroma 本地向量库，支持持久化存储 chunk embedding 和来源 metadata。"
        )
        gr.Markdown("建议先点击‘检索资料片段’查看结果是否相关；如果相关，再点击‘基于当前检索结果生成回答’，这样可以避免无关资料导致 RAG 胡答。")

        rebuild_semantic_button = gr.Button("重建 Chroma 向量索引")
        rebuild_semantic_output = gr.Textbox(label="索引构建结果", lines=8)

        smart_query_input = gr.Textbox(
            label="输入问题",
            placeholder="例如：这个训练脚本是怎么降低显存占用的？",
        )

        smart_top_k = gr.Slider(
            minimum=1,
            maximum=10,
            value=5,
            step=1,
            label="返回/参考片段数量",
        )

        use_query_rewrite = gr.Checkbox(
            label="启用查询改写与混合检索（更准但稍慢）",
            value=True,
        )

        use_reranker = gr.Checkbox(
            label="启用 reranker 重排序（更准但更慢）",
            value=False,
        )

        retrieve_button = gr.Button("1. 检索资料片段")
        retrieve_output = gr.Markdown(label="检索结果")

        answer_button = gr.Button("2. 基于当前检索结果生成回答")
        answer_output = gr.Markdown(label="RAG 回答")

        retrieved_state = gr.State(value=None)

        rebuild_semantic_button.click(
            fn=rebuild_embedding_index,
            inputs=None,
            outputs=rebuild_semantic_output,
        )

        retrieve_button.click(
            fn=smart_retrieve,
            inputs=[smart_query_input, smart_top_k, use_query_rewrite, use_reranker],
            outputs=[retrieve_output, retrieved_state],
        )

        answer_button.click(
            fn=answer_from_cached_results,
            inputs=[smart_query_input, retrieved_state],
            outputs=answer_output,
        )

    with gr.Tab("查看知识库"):
        gr.Markdown("查看已经保存的资料列表，复制资料 ID 后可以进入详情页查看完整内容。")
        refresh_button = gr.Button("刷新资料列表")
        library_output = gr.Markdown(label="资料列表")
        refresh_button.click(fn=show_library, inputs=None, outputs=library_output)

    with gr.Tab("查看详情"):
        gr.Markdown("根据资料 ID 查看完整结构化总结、原文件路径和原文预览。")
        detail_id_input = gr.Textbox(label="资料 ID", placeholder="例如：20260508_153012")
        show_original_checkbox = gr.Checkbox(label="显示原文件内容预览", value=True)
        detail_button = gr.Button("查看资料详情")
        detail_info_output = gr.Markdown(label="资料信息")
        detail_summary_output = gr.Markdown(label="AI 总结")
        detail_original_output = gr.Textbox(label="原文预览", lines=20)
        detail_button.click(
            fn=view_entry_detail,
            inputs=[detail_id_input, show_original_checkbox],
            outputs=[detail_info_output, detail_summary_output, detail_original_output],
        )

    with gr.Tab("关键词搜索"):
        gr.Markdown("适合搜索明确词，例如 LoRA、Qwen、Trainer、bf16。英文大小写会自动统一。")
        search_input = gr.Textbox(
            label="输入搜索关键词",
            placeholder="例如：LoRA、Transformer、RAG、Qwen、Trainer",
        )
        search_button = gr.Button("搜索")
        search_output = gr.Markdown(label="搜索结果")
        search_button.click(fn=search_library, inputs=search_input, outputs=search_output)

    with gr.Tab("标签筛选"):
        gr.Markdown("按标签、资料类型和难度筛选资料，适合快速定位某类学习材料。")
        show_tags_button = gr.Button("查看所有标签")
        all_tags_output = gr.Markdown()
        tag_filter_input = gr.Textbox(
            label="标签关键词",
            placeholder="例如：LoRA，RAG，Transformer。多个标签用逗号分隔。",
        )
        doc_type_filter = gr.Dropdown(
            label="资料类型",
            choices=["全部", "论文", "博客", "代码", "笔记", "教程", "其他"],
            value="全部",
        )
        difficulty_filter = gr.Dropdown(
            label="难度",
            choices=["全部", "入门", "中等", "偏难"],
            value="全部",
        )
        filter_button = gr.Button("按条件筛选")
        filter_output = gr.Markdown(label="筛选结果")
        show_tags_button.click(fn=list_all_tags, inputs=None, outputs=all_tags_output)
        filter_button.click(
            fn=filter_library,
            inputs=[tag_filter_input, doc_type_filter, difficulty_filter],
            outputs=filter_output,
        )

    with gr.Tab("删除资料"):
        gr.Markdown("删除知识库记录，并同步清理向量索引。可选择是否同时删除保存的原文件。")
        delete_id_input = gr.Textbox(label="要删除的资料 ID", placeholder="例如：20260508_153012")
        delete_file_checkbox = gr.Checkbox(label="同时删除保存的原文件", value=True)
        delete_button = gr.Button("删除资料")
        delete_result = gr.Textbox(label="删除结果", lines=6)
        library_after_delete = gr.Markdown(label="删除后的知识库")
        delete_button.click(
            fn=delete_entry,
            inputs=[delete_id_input, delete_file_checkbox],
            outputs=[delete_result, library_after_delete],
        )

    with gr.Tab("孤儿文件处理"):
        gr.Markdown("处理 data/files 中仍存在但没有知识库记录的文件。可以重新总结入库，或直接删除释放空间。")
        scan_orphan_button = gr.Button("扫描孤儿文件")
        orphan_output = gr.Markdown(label="孤儿文件列表")
        orphan_filename_input = gr.Textbox(
            label="要处理的孤儿文件名",
            placeholder="从扫描结果中复制完整文件名，例如：20260508_153012_test.md",
        )
        restore_button = gr.Button("重新总结并入库")
        restore_result = gr.Textbox(label="处理结果", lines=8)
        library_after_restore = gr.Markdown(label="恢复后的知识库")
        delete_orphan_button = gr.Button("删除孤儿文件")
        delete_orphan_result = gr.Textbox(label="处理结果", lines=6)
        scan_orphan_button.click(fn=list_orphan_files, inputs=None, outputs=orphan_output)
        restore_button.click(
            fn=restore_orphan_file,
            inputs=orphan_filename_input,
            outputs=[restore_result, library_after_restore],
        )
        delete_orphan_button.click(
            fn=delete_orphan_file,
            inputs=orphan_filename_input,
            outputs=[delete_orphan_result, orphan_output],
        )


if __name__ == "__main__":
    ensure_dirs()
    demo.launch()
