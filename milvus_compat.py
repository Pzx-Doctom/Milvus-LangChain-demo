"""Milvus / langchain-milvus 兼容性补丁（集中放置，供 ingest 与 rag 共用）。

问题背景：
    pymilvus >= 2.6.x 的 MilvusClient 使用私有 alias（形如 "cm-<id>"），
    且不会把它注册进全局 connections 表；而 langchain-milvus 0.3.x 内部的
    旧式 `Collection(using=alias)` API 需要该 alias 已建立连接，否则抛
    ConnectionNotExistException: should create connection first。

    langchain-milvus 当前最新为 0.3.3（无 1.x 版本），其依赖要求
    pymilvus >= 2.6.0，因此无法通过降版本解决，只能在此处兜底。

修复方式：
    猴子补丁：拦截 Collection.__init__ 的 ConnectionNotExistException，
    用项目连接参数（host/port）按需补建该 alias 的连接。补丁为全局生效，
    只需在任意调用 Milvus 向量库前 import 一次本模块即可。
"""
from config import MILVUS_HOST, MILVUS_PORT
from pymilvus import connections
from pymilvus.exceptions import ConnectionNotExistException
from pymilvus.orm.collection import Collection as _MilvusCollection

_orig_collection_init = _MilvusCollection.__init__


def _patched_collection_init(self, name, using="default", **kwargs):
    try:
        _orig_collection_init(self, name, using=using, **kwargs)
    except ConnectionNotExistException:
        connections.connect(alias=using, host=MILVUS_HOST, port=int(MILVUS_PORT))
        _orig_collection_init(self, name, using=using, **kwargs)


_MilvusCollection.__init__ = _patched_collection_init
