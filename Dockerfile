# 使用轻量级 Python 3.12 官方基础镜像，控制最终生产镜像体积
FROM python:3.12-slim

# 设置基础运行时环境变量：禁用 .pyc 生成、实时输出日志、将虚拟环境加入 PATH
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PATH="/app/.venv/bin:$PATH"

# 设置容器内工作目录
WORKDIR /app

# 通过清华镜像安装轻量包管理器 uv（不额外安装 gcc/curl 等重型工具）
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple uv

# 先单独复制依赖清单，充分利用 Docker 层缓存（仅改业务代码时不重装依赖）
COPY pyproject.toml uv.lock ./

# 严格按锁文件安装生产依赖，跳过开发依赖与本地 editable 安装（本项目为应用模式）
RUN uv sync --frozen --no-dev --no-install-project

# 复制业务代码、极简 Web UI 静态文件与评测语料（供初始化灌库使用）
COPY app ./app
COPY static ./static
COPY eval/corpus.json ./eval/corpus.json

# 创建非 root 系统用户 aegis 并授予工作目录权限（容器最小权限原则）
RUN groupadd --system aegis \
    && useradd --system --gid aegis --create-home aegis \
    && chown -R aegis:aegis /app

# 切换为非 root 用户运行后续预热与服务进程
USER aegis

# 构建阶段预热 jieba 默认分词词典缓存，消除容器启动后首次混合检索约 380ms 的冷启动卡顿
RUN python -c "import jieba; jieba.initialize()"

# 声明容器内部监听端口（仅在 Docker 内部网络由 Nginx 反代，不直接暴露宿主机）
EXPOSE 8000

# 使用 Python 标准库执行容器健康检查，避免额外安装 curl 增大镜像体积
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

# 针对 2C2G/2C4G 轻量云服务器使用单 Worker 异步事件循环运行 Uvicorn，避免多进程重复加载词典导致 OOM
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
