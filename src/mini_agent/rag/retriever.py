"""基于 AST 语义切分 + BM25 词法检索 + 轻量向量检索 + RRF 融合的代码知识库。"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from mini_agent.tools.ast_tools import extract_python_symbols
from mini_agent.tools.base import BaseTool, ToolResult
from mini_agent.tools.builtin import IGNORED_DIRS

EmbedFn = Callable[[str], dict[str, float] | list[float]]


@dataclass(frozen=True)
class CodeChunk:
    """按 AST 函数/类或固定滑窗切分出的代码语义块。"""

    file_path: str
    symbol_name: str
    start_line: int
    end_line: int
    content: str


def tokenize_code(text: str) -> list[str]:
    """代码友好分词器：拆分驼峰命名、下划线标识符与中英文词元。"""
    # 先拆分驼峰（如 applyDiscount -> apply Discount）
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    spaced = spaced.replace("_", " ")
    # 抽取英文数字词元与中文单字/双字
    tokens = re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]", spaced.lower())
    return tokens


def char_ngram_vector(text: str, n: int = 3) -> dict[str, float]:
    """零依赖轻量字符 n-gram 归一化稀疏向量，用于语义/子串相似度召回。"""
    cleaned = re.sub(r"\s+", " ", text.lower()).strip()
    if len(cleaned) < n:
        return {cleaned: 1.0} if cleaned else {}
    counts = Counter(cleaned[i : i + n] for i in range(len(cleaned) - n + 1))
    norm = math.sqrt(sum(v * v for v in counts.values()))
    if norm == 0:
        return {}
    return {k: v / norm for k, v in counts.items()}


def cosine_similarity(vec_a: dict[str, float] | list[float], vec_b: dict[str, float] | list[float]) -> float:
    """兼容稀疏字典向量与稠密浮点向量的余弦相似度计算。"""
    if isinstance(vec_a, dict) and isinstance(vec_b, dict):
        if len(vec_a) > len(vec_b):
            vec_a, vec_b = vec_b, vec_a
        return sum(val * vec_b.get(key, 0.0) for key, val in vec_a.items())
    if isinstance(vec_a, list) and isinstance(vec_b, list) and len(vec_a) == len(vec_b):
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        na = math.sqrt(sum(a * a for a in vec_a))
        nb = math.sqrt(sum(b * b for b in vec_b))
        return dot / (na * nb) if na and nb else 0.0
    return 0.0


class HybridCodeRetriever:
    """代码仓库混合检索器：AST 函数级切分 + Okapi BM25 + 向量相似度 + RRF 融合排序。"""

    def __init__(self, repo_root: Path, embed_fn: EmbedFn | None = None) -> None:
        self.repo_root = repo_root
        self.embed_fn = embed_fn or char_ngram_vector
        self.chunks: list[CodeChunk] = []
        self._doc_tokens: list[list[str]] = []
        self._doc_tf: list[Counter[str]] = []
        self._idf: dict[str, float] = {}
        self._avgdl: float = 1.0
        self._vectors: list[dict[str, float] | list[float]] = []

    def build_index(self) -> int:
        """扫描仓库源码，按 AST 符号切分并构建 BM25 与向量索引。"""
        self.chunks.clear()
        for root, dirs, files in os.walk(self.repo_root):
            dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
            for fname in sorted(files):
                if not fname.endswith(".py"):
                    continue
                fpath = Path(root) / fname
                rel = fpath.relative_to(self.repo_root).as_posix()
                symbols = extract_python_symbols(fpath, rel)
                if symbols:
                    for sym in symbols:
                        # 类节点只索引类签名与类级 docstring（首个 def 之前），避免与内部方法块重复索引
                        if sym.kind == "class":
                            header_lines: list[str] = []
                            for ln in sym.code.splitlines():
                                stripped = ln.lstrip()
                                if header_lines and (stripped.startswith("def ") or stripped.startswith("async def ")):
                                    break
                                header_lines.append(ln)
                            header_preview = "\n".join(header_lines).strip()
                            if header_preview:
                                end_ln = sym.start_line + len(header_lines) - 1
                                self.chunks.append(CodeChunk(rel, sym.name, sym.start_line, end_ln, header_preview))
                        else:
                            self.chunks.append(CodeChunk(rel, sym.name, sym.start_line, sym.end_line, sym.code))
                else:
                    # 无类/函数的脚本文件按 40 行滑窗兜底切块
                    lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
                    for start in range(0, len(lines), 35):
                        end = min(len(lines), start + 40)
                        snippet = "\n".join(lines[start:end])
                        if snippet.strip():
                            self.chunks.append(CodeChunk(rel, "<module>", start + 1, end, snippet))

        # 构建 BM25 索引
        self._doc_tokens = [tokenize_code(f"{c.file_path} {c.symbol_name}\n{c.content}") for c in self.chunks]
        self._doc_tf = [Counter(toks) for toks in self._doc_tokens]
        n_docs = len(self.chunks)
        self._avgdl = (sum(len(t) for t in self._doc_tokens) / n_docs) if n_docs else 1.0

        df: Counter[str] = Counter()
        for tf in self._doc_tf:
            for term in tf:
                df[term] += 1
        self._idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

        # 构建轻量向量索引
        self._vectors = [self.embed_fn(f"{c.symbol_name}\n{c.content}") for c in self.chunks]
        return len(self.chunks)

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> list[float]:
        q_tokens = tokenize_code(query)
        scores: list[float] = []
        for idx, tf in enumerate(self._doc_tf):
            dl = len(self._doc_tokens[idx]) or 1
            score = 0.0
            for term in q_tokens:
                if term not in tf:
                    continue
                freq = tf[term]
                idf = self._idf.get(term, 0.0)
                score += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / self._avgdl))
            scores.append(score)
        return scores

    def search(self, query: str, top_k: int = 5, rrf_k: int = 60) -> list[tuple[CodeChunk, float]]:
        """执行 BM25 + 向量双路召回，使用 RRF（倒数排名融合）输出 Top-K 结果。"""
        if not self.chunks:
            self.build_index()
        if not self.chunks:
            return []

        bm25_scores = self._bm25_scores(query)
        q_vec = self.embed_fn(query)
        vec_scores = [cosine_similarity(q_vec, doc_vec) for doc_vec in self._vectors]

        bm25_ranked = sorted(range(len(self.chunks)), key=lambda i: bm25_scores[i], reverse=True)
        vec_ranked = sorted(range(len(self.chunks)), key=lambda i: vec_scores[i], reverse=True)

        bm25_rank = {doc_idx: rank for rank, doc_idx in enumerate(bm25_ranked, start=1)}
        vec_rank = {doc_idx: rank for rank, doc_idx in enumerate(vec_ranked, start=1)}

        fused: list[tuple[int, float]] = []
        for doc_idx in range(len(self.chunks)):
            # 过滤双路得分全为 0 的完全无关块
            if bm25_scores[doc_idx] <= 0.0 and vec_scores[doc_idx] <= 0.02:
                continue
            rrf_score = (1.0 / (rrf_k + bm25_rank[doc_idx])) + (1.0 / (rrf_k + vec_rank[doc_idx]))
            fused.append((doc_idx, rrf_score))

        fused.sort(key=lambda item: item[1], reverse=True)
        return [(self.chunks[idx], score) for idx, score in fused[:top_k]]


class HybridCodeSearchTool(BaseTool):
    """面向代码仓的混合语义+符号检索工具。"""

    name = "search_code_hybrid"
    description = (
        "基于 AST 函数级切分与 BM25+向量 RRF 混合召回检索最相关的代码片段。"
        "当你不确定具体标识符名字、只知道业务语义或报错描述时优先使用。"
    )
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "业务描述、函数语义或报错关键词。"},
            "top_k": {"type": "integer", "description": "返回最相关代码片段数量，默认 5（上限 10）。"},
        },
        "required": ["query"],
    }

    def __init__(self, repo_root: Path) -> None:
        self.retriever = HybridCodeRetriever(repo_root)

    def run(self, query: str, top_k: int = 5) -> ToolResult:
        k = max(1, min(top_k, 10))
        self.retriever.build_index()
        results = self.retriever.search(query, top_k=k)
        if not results:
            return ToolResult(success=True, output=f"未检索到与 `{query}` 相关的代码片段。")

        blocks: list[str] = []
        for rank, (chunk, score) in enumerate(results, start=1):
            preview_lines = chunk.content.splitlines()[:18]
            snippet = "\n".join(preview_lines)
            if len(chunk.content.splitlines()) > 18:
                snippet += "\n... [代码较长，请用 read_file 按行号查看完整内容]"
            blocks.append(
                f"[{rank}] {chunk.file_path}:{chunk.start_line}-{chunk.end_line} "
                f"({chunk.symbol_name} | score={score:.4f})\n{snippet}"
            )
        return ToolResult(success=True, output="\n\n".join(blocks))
