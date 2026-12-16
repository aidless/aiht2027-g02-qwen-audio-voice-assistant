"""讲义检索问答文字基线（仅标准库，不依赖 sklearn/numpy）。

fixture 为自建小讲义语料：8 段 Python 课程短段落 + 10 道文字题。
方法：TF-IDF（平滑 idf）余弦打分选段，段内按词重叠选句抽取式回答；
最高分低于阈值则拒答。语音链路（Qwen-Audio）未测，不在本模块范围。
"""

from __future__ import annotations

import math
import re
from collections import Counter

# --- 自建小讲义语料 fixture（synthetic fixture，非真实课程讲义） ---
CORPUS: list[dict] = [
    {
        "id": "p_list",
        "topic": "list",
        "text": (
            "Python 列表 list 用方括号创建，是可变序列。用 append(python list append 方法)向列表末尾添加元素，例如 nums.append(3)。"
            "用索引访问元素，例如 nums[0] 取第一个元素；切片 nums[1:3] 取子列表。遍历列表常用 for 循环逐个取出元素。"
        ),
    },
    {
        "id": "p_dict",
        "topic": "dict",
        "text": (
            "Python 字典 dict 用键值对 key value 创建，通过 key 访问对应的 value。用 dict.get(key, 默认值) 取值，key 不存在时返回默认值而不报错。"
            "用 items() 方法遍历字典时同时得到 key 和 value。字典的 key 必须是不可变对象，例如字符串或数字。"
        ),
    },
    {
        "id": "p_function",
        "topic": "function",
        "text": (
            "Python 函数用 def 关键字定义，例如 def add(a, b): 后跟缩进的函数体。调用函数时把参数传进括号，函数用 return 返回结果。"
            "默认参数在定义函数时写默认值，调用时可以省略。函数内部定义的局部变量只在本次调用内有效。"
        ),
    },
    {
        "id": "p_loop",
        "topic": "loop",
        "text": (
            "Python 循环包括 for 循环和 while 循环。for 循环逐个迭代序列中的元素，适合已知次数的重复。用 range(n) 可以生成要迭代的整数序列。"
            "while 循环在条件为真时重复执行，循环体里要更新条件变量避免死循环。break 跳出循环，continue 跳过本次循环剩余语句。"
        ),
    },
    {
        "id": "p_exception",
        "topic": "exception",
        "text": (
            "Python 异常处理用 try except 语句。把可能出错的代码放进 try 块，异常发生时跳转到对应的 except 块处理，不会让程序直接崩溃。"
            "ZeroDivisionError 是除零异常，ValueError 是值不合法异常。try 块后面可以跟 else 和 finally，finally 中的代码总会执行。"
        ),
    },
    {
        "id": "p_string",
        "topic": "string",
        "text": (
            "Python 字符串 str 是不可变序列，用引号创建。字符串 split 方法按分隔符切成列表，join 方法把列表拼回字符串，strip 方法去掉两端空白。"
            "字符串可以用 + 拼接，也可以用 f-string 嵌入变量。索引和切片同样适用于字符串，但不能直接改其中某个字符。"
        ),
    },
    {
        "id": "p_class",
        "topic": "class",
        "text": (
            "Python 类用 class 关键字定义，用来把数据和操作打包成对象。__init__ 方法在创建对象时自动执行，self 代表对象本身。"
            "通过 对象.属性名 读取属性，通过 对象.方法名() 调用方法。类可以定义多个实例共享的属性和方法。"
        ),
    },
    {
        "id": "p_file",
        "topic": "file_io",
        "text": (
            "Python 文件读写用 open 打开文件，推荐使用 with 语句管理文件对象，用完自动关闭。read() 读取全部内容，readline() 逐行读取，write() 写入字符串。"
            "打开文件时模式参数 r 表示读取，w 表示写入会清空原文件，a 表示在末尾追加。用 encoding 参数指定 utf-8 避免中文乱码。"
        ),
    },
]

# 每题标注期望段 id 与答案应含关键词（任一命中算关键词对）
QUESTIONS: list[dict] = [
    {"id": "q1", "question": "如何用 append 向 Python 列表添加一个元素？", "expected_passage": "p_list", "expected_keywords": ["append"]},
    {"id": "q2", "question": "字典 dict.get 中 key 不存在时如何返回默认值？", "expected_passage": "p_dict", "expected_keywords": ["get", "默认值"]},
    {"id": "q3", "question": "函数调用时用 return 返回什么结果？", "expected_passage": "p_function", "expected_keywords": ["return"]},
    {"id": "q4", "question": "for 循环中 range(n) 生成什么序列？", "expected_passage": "p_loop", "expected_keywords": ["range"]},
    {"id": "q5", "question": "try except 异常处理在报错时怎样跳转处理？", "expected_passage": "p_exception", "expected_keywords": ["except", "try"]},
    {"id": "q6", "question": "字符串 str 的 split 和 join 方法有什么区别？", "expected_passage": "p_string", "expected_keywords": ["split", "join"]},
    {"id": "q7", "question": "__init__ 方法中 self 代表什么？", "expected_passage": "p_class", "expected_keywords": ["__init__", "self"]},
    {"id": "q8", "question": "用 open 和 with 读写文件时 read 和 write 怎么用？", "expected_passage": "p_file", "expected_keywords": ["read", "write", "open"]},
    {"id": "q9", "question": "Python 列表切片 nums[1:3] 取的是什么？", "expected_passage": "p_list", "expected_keywords": ["切片"]},
    {"id": "q10", "question": "字典遍历时 items() 如何同时得到 key 和 value？", "expected_passage": "p_dict", "expected_keywords": ["items"]},
]

DEFAULT_THRESHOLD = 0.12  # 校准依据：真题最低分 0.17、无关中文问句 0.084，取其间


def tokenize(text: str) -> list[str]:
    """英文词/标识符整体成 token；中文连续段产生单字+二元组 token。"""
    tokens: list[str] = []
    for m in re.finditer(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]+", text):
        seg = m.group(0)
        if seg.isascii():
            tokens.append(seg.lower())
        else:
            tokens.extend(list(seg))
            tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
    return tokens


def _norm(vec: dict[str, float]) -> float:
    return math.sqrt(sum(v * v for v in vec.values()))


class TfidfIndex:
    """标准库 TF-IDF 索引：tf 为词频，idf=log((N+1)/(df+1))+1。"""

    def __init__(self, corpus: list[dict]) -> None:
        self.corpus = corpus
        self._df: Counter = Counter()
        self._doc_tokens: dict[str, list[str]] = {}
        for doc in corpus:
            toks = tokenize(doc["text"])
            self._doc_tokens[doc["id"]] = toks
            for tok in set(toks):
                self._df[tok] += 1
        n = len(corpus)
        self._idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in self._df.items()}
        self._vectors: dict[str, dict[str, float]] = {}
        for doc in corpus:
            tf = Counter(self._doc_tokens[doc["id"]])
            vec = {t: cnt * self._idf[t] for t, cnt in tf.items()}
            norm = _norm(vec)
            self._vectors[doc["id"]] = {t: v / norm for t, v in vec.items()} if norm else {}

    def idf(self, token: str) -> float:
        return self._idf.get(token, 0.0)

    def scores(self, query: str) -> list[tuple[str, float]]:
        """返回按余弦分降序的 (doc_id, score)；词表外 query token 跳过。"""
        q_tf = Counter(t for t in tokenize(query) if t in self._idf)
        if not q_tf:
            return [(d["id"], 0.0) for d in self.corpus]
        q_vec = {t: cnt * self._idf[t] for t, cnt in q_tf.items()}
        q_norm = _norm(q_vec)
        if not q_norm:
            return [(d["id"], 0.0) for d in self.corpus]
        q_unit = {t: v / q_norm for t, v in q_vec.items()}
        out = []
        for doc in self.corpus:
            dv = self._vectors[doc["id"]]
            score = sum(w * dv.get(t, 0.0) for t, w in q_unit.items())
            out.append((doc["id"], score))
        out.sort(key=lambda x: (-x[1], x[0]))
        return out

    def search(self, query: str, top_k: int = 3) -> list[tuple[str, float]]:
        return self.scores(query)[:top_k]


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[。！？])", text)
    return [p.strip() for p in parts if p.strip()]


def extract_answer(query: str, passage_text: str, index: TfidfIndex) -> str:
    """段内选与 query 的 idf 加权重叠最高的句子（按句长开方归一防长句占优）。"""
    q_set = set(tokenize(query))
    best, best_score = "", -1.0
    for sent in split_sentences(passage_text):
        toks = tokenize(sent)
        s = sum(index.idf(t) for t in set(toks) & q_set) / math.sqrt(max(1, len(toks)))
        if s > best_score:
            best, best_score = sent, s
    return best


def answer_question(query: str, index: TfidfIndex, threshold: float = DEFAULT_THRESHOLD) -> dict:
    ranked = index.scores(query)
    top_id, top_score = ranked[0] if ranked else ("", 0.0)
    if top_score < threshold:
        return {"question": query, "passage_id": top_id, "score": top_score,
                "answer": None, "refused": True}
    doc = next(d for d in index.corpus if d["id"] == top_id)
    return {"question": query, "passage_id": top_id, "score": top_score,
            "answer": extract_answer(query, doc["text"], index), "refused": False}


def evaluate(questions: list[dict] | None = None, threshold: float = DEFAULT_THRESHOLD) -> dict:
    qs = questions if questions is not None else QUESTIONS
    index = TfidfIndex(CORPUS)
    rows, correct = [], 0
    for q in qs:
        r = answer_question(q["question"], index, threshold)
        ans = (r["answer"] or "").lower()
        kw_ok = any(k.lower() in ans for k in q.get("expected_keywords", []))
        ok = (not r["refused"]) and r["passage_id"] == q["expected_passage"] and kw_ok
        correct += int(ok)
        rows.append({**q, **r, "correct": ok, "keyword_hit": kw_ok})
    return {
        "method": "tfidf_cosine+extractive_sentence_stdlib_only",
        "corpus_size": len(CORPUS),
        "n_questions": len(qs),
        "n_correct": correct,
        "accuracy": correct / len(qs) if qs else 0.0,
        "n_refused": sum(1 for r in rows if r["refused"]),
        "threshold": threshold,
        "results": rows,
        "limitations": "自建 synthetic fixture 小语料；文字链路先行，语音链路未测",
    }
