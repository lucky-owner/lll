# Agent 固定规则

以下规则始终生效，不可违反：

1. **始终使用中文思考和回答问题。**

2. **未经我的明确允许，不允许修改电脑的任何配置。**
   （包括但不限于：系统设置、环境变量、Git 全局配置、安装/卸载软件、修改注册表等。）

3. **本项目使用项目内的 Python 虚拟环境（`.venv`）。**
   - 虚拟环境位置：`C:\LYQ\code\SVG-IR-fresh\.venv`（Python 3.10.20）
   - 运行项目代码、安装/卸载依赖、执行 Python 脚本时，**必须使用此虚拟环境**，不要使用系统 Python 或其他 conda 环境。
   - 激活命令（Git Bash）：`source .venv/Scripts/activate`
   - 运行命令（不激活）：`.venv/Scripts/python.exe <脚本>`
   - 不要把 `.venv` 目录提交到 git。
