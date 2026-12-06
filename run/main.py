import argparse
import json
import sqlite3
import sys
from pathlib import Path
from urllib.parse import urlsplit

import requests

from images import generate
from retrieval import RetrievalEngine
from review import evaluate, revise
from settings import PATHS, configure


def arguments():
    parser = argparse.ArgumentParser(description="戏曲三视图科研流程")
    parser.add_argument("prompt", help="待处理的戏曲角色提示词")
    parser.add_argument("--graph-db", type=Path, required=True, help="已有 KG2 SQLite 图谱")
    parser.add_argument("--dataset", type=Path, help="已有资料目录，图片相对路径与图谱一致")
    parser.add_argument("--output", type=Path, help="用于保存本次结果的空目录")
    parser.add_argument(
        "--until",
        choices=("parse", "retrieve", "generate", "evaluate", "revise"),
        default="revise",
        help="运行到指定阶段，默认在有可修复冲突时重生成一次",
    )
    parser.add_argument(
        "--mode", choices=("strict", "grounded", "creative"), default="grounded", help="检索证据策略"
    )
    parser.add_argument("--chat-url", help="本地视觉语言服务的 chat/completions 地址")
    parser.add_argument("--chat-model", default="Qwen3.8-27B-FP8", help="本地视觉语言模型名称")
    parser.add_argument("--image-url", help="本地千问生图服务的基础地址")
    parser.add_argument(
        "--embedding-url", default="http://127.0.0.1:30111/embedding", help="向量服务基础地址"
    )
    parser.add_argument(
        "--embedding-model", default="qwen3-vl-embedding-2b-finetuned", help="向量服务模型名称"
    )
    parser.add_argument("--milvus-url", default="http://127.0.0.1:19531", help="已有 Milvus 服务地址")
    parser.add_argument("--collection", default="opera_kg2_multimodal_v1", help="已有 Milvus 集合")
    parser.add_argument("--no-vectors", action="store_true", help="只使用图谱与全文召回")
    parser.add_argument(
        "--metadata-only", action="store_true", help="用本地规则解析并按记录选择参考，不做视觉核验"
    )
    args = parser.parse_args()
    if not args.prompt.strip():
        parser.error("提示词不能为空")
    if args.until != "parse" and (args.dataset is None or args.output is None):
        parser.error("检索及后续阶段需要 --dataset 和 --output")
    if (not args.metadata_only or args.until in {"evaluate", "revise"}) and not args.chat_url:
        parser.error("提示词模型解析、视觉核验和成品评价需要 --chat-url")
    if args.until in {"generate", "evaluate", "revise"} and not args.image_url:
        parser.error("生图需要 --image-url")
    for url in (args.chat_url, args.image_url, args.embedding_url, args.milvus_url):
        if url:
            parts = urlsplit(url)
            if (
                parts.scheme not in {"http", "https"}
                or not parts.hostname
                or parts.username
                or parts.password
            ):
                parser.error("服务地址必须为不含凭据的 HTTP 或 HTTPS URL")
    return args


def save(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.write("\n")


def execute(args):
    configure(args)
    engine = RetrievalEngine()
    engine.progress = lambda stage, message: print(message, file=sys.stderr)
    if args.until == "parse":
        print(
            json.dumps(
                engine.analyze(args.prompt, use_model=not args.metadata_only), ensure_ascii=False, indent=2
            )
        )
        return

    output = PATHS["output"]
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"输出目录须为空：{output}")
    retrieval = engine.rank(args.prompt, mode=args.mode, use_vectors=not args.no_vectors)
    validation = engine.validate_bundle(retrieval["reference_bundle"], retrieval["analysis"])
    retrieval["validation"] = validation
    save(output / "retrieval.json", retrieval)
    if args.until == "retrieve":
        return
    if not validation["valid"]:
        raise ValueError("参考包未通过校验：" + "、".join(validation["violations"]))

    original = generate(args.prompt, retrieval, output / "original.png")
    save(output / "generation.json", original)
    if args.until == "generate":
        return

    def progress(message):
        print(message, file=sys.stderr)

    original["evaluation"] = evaluate(args.prompt, original, retrieval, progress)
    save(output / "evaluation.json", original["evaluation"])
    if args.until == "evaluate":
        return

    revised = revise(args.prompt, original, output / "revised.png")
    if revised is None:
        save(output / "revision.json", {"status": "skipped", "reason": "没有可修复的明确冲突"})
        return
    save(output / "revision.json", revised)
    save(output / "reevaluation.json", evaluate(args.prompt, revised, retrieval, progress))


if __name__ == "__main__":
    try:
        execute(arguments())
    except (OSError, ValueError, RuntimeError, sqlite3.Error, requests.RequestException) as error:
        print(f"运行失败：{error}", file=sys.stderr)
        sys.exit(1)
