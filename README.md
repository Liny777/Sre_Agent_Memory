# SRE Agent Memory Service

AgentScope `2.0.11` 通过 HTTP 调用独立的 Memory Service。服务以 SQLite 保存任务和审核状态，通过 ReMe `0.4.2.3` 写入正式 Workspace 并提供 BM25 召回。基础配置提供单实例 Agent 记忆。APP POC 可通过本地策略显式开启，按租户、应用和环境共享经审核的 APP 事实。

内网部署从 Docker 镜像构建和导入开始，按运行手册配置凭据、持久数据目录、验收和回滚。[内网启动与部署](docs/内网启动与部署.md)

## 1 安装和运行

在 macOS 或 Linux 上，从仓库根目录安装 Python 3.12 依赖。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

用临时目录运行完整闭环。程序会验证待审隔离、请求幂等、索引确认、越权拒绝、真实 AgentScope 注入以及停用。

```sh
.venv/bin/python -m reme_local.demo
```

## 2 启动独立服务

在第一个终端从项目目录启动。默认数据目录为 `.local-data`。

```sh
export MEMORY_AGENT_TOKEN=local-agent-example
export MEMORY_REVIEWER_TOKEN=local-reviewer-example
.venv/bin/python -m uvicorn reme_local.service:create_app --factory --host 127.0.0.1 --port 8765
```

在第二个终端从同一目录连接。

```sh
MEMORY_AGENT_TOKEN=local-agent-example MEMORY_REVIEWER_TOKEN=local-reviewer-example \
  .venv/bin/python -m reme_local.demo --base-url http://127.0.0.1:8765
```

本机 OpenAPI 页面位于 `http://127.0.0.1:8765/docs`。宿主和审核员使用各自的 Bearer token。默认授权范围为 `demo / ops / checkout / test`，可通过环境变量设置一组试点范围。服务以单进程运行，每个数据目录只有一个写入进程。可设置 `MEMORY_DATA_DIR` 指向另一个本地数据目录。

### APP 记忆试点

从包含 APP 代码的工作树运行，设置 `MEMORY_APP_POLICY_FILE` 读取本地凭据及授权范围。策略可为同一应用配置读写 Agent、APP 只读 Agent 和该应用环境的审核员。每次提交跟踪 `job_id`，同一 APP 事实各版本使用同一个 `memory_id`。APP 容器使用从当前源码构建的新标签。[APP 启动、策略与验收](docs/内网启动与部署.md#6-app-记忆试点)

```sh
.venv/bin/python -m unittest discover -s tests -p 'test_app*.py' -v
```

## 3 接入 AgentScope

复用宿主管理的 `httpx.AsyncClient`，以 Memory Service URL 初始化 `base_url`，从宿主可信任务上下文取得 `scope`。

```python
from reme_local.middleware import MemoryServiceClient, SREMemoryMiddleware

middleware = SREMemoryMiddleware(MemoryServiceClient(http_client, token=service_token))
agent = Agent(..., middlewares=[middleware])

with middleware.for_run(run_id=run_id, query=question, scope=scope):
    response = await agent.reply(user_message)
```

流式调用同样用 `for_run` 包住整个 `reply_stream` 的迭代。每个绑定最多查询一次，召回内容以 `HintBlock` 传给该任务第一次模型调用。提示上限为 2,000 UTF-8 字节，常规调用的总时限为 1 秒。超时、HTTP 错误、响应异常和无结果时继续诊断。任务完成后由宿主按用户操作提交证据摘要。

## 4 验证 Auto Memory

以下测试用合成证据和本地 OpenAI 兼容模拟端点驱动真正的 ReMe Auto Memory，验证 Staging 内实际生成的 Daily、Session 及重试行为。

```sh
.venv/bin/python -m unittest discover -s tests -v
```

测试真实提取模型时，将 `MEMORY_EXTRACT_WITH_LLM` 设为 `1`，并按批准的模型服务设置 `LLM_BACKEND`、`LLM_MODEL_NAME`、`LLM_BASE_URL`、`LLM_API_KEY` 再启动。OpenAI 兼容后端使用 `LLM_BACKEND=openai`。默认演示校验的是确定性候选文本，模型模式可从 OpenAPI 页面提交脱敏任务并查看候选。内网验证使用批准的模型、真实脱敏证据和业务审批。

## 代码入口

| 文件 | 职责 |
| --- | --- |
| [`middleware.py`](reme_local/middleware.py) | AgentScope 一次召回、HTTP 时限、临时上下文注入 |
| [`provider.py`](reme_local/provider.py) | ReMe Workspace、Auto Memory、BM25、索引版本确认 |
| [`service.py`](reme_local/service.py) | 本地 HTTP、任务状态、审核发布、停用和 SQLite 恢复 |
| [`schema.py`](reme_local/schema.py) | 传输契约、脱敏和来源引用 |
| [`access.py`](reme_local/access.py) | Agent 与 APP 访问范围、本地策略和审核权 |
| [`app_workspaces.py`](reme_local/app_workspaces.py) | APP 上线 Workspace 隔离和 ReMe SDK 复用 |

部署流程及后续接入 PG、服务身份、任务数据和运维资产 UI 的核对项见运行手册。[内网启动与部署](docs/内网启动与部署.md)
