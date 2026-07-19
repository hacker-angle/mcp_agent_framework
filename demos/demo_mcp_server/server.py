# demos/demo_mcp_server/server.py
from flask import Flask, request, jsonify
from search_tool import web_search, WEB_SEARCH_TOOL_DEF
from vector_cpu_tool import vector_search, VECTOR_SEARCH_TOOL_DEF

app = Flask(__name__)
ALL_TOOLS = [WEB_SEARCH_TOOL_DEF, VECTOR_SEARCH_TOOL_DEF]
TOOL_MAP = {
    "web_search": web_search,
    "vector_search": vector_search
}

# 获取全部工具列表接口
@app.route("/tools/list", methods=["GET"])
def list_tools():
    return jsonify({"tools": ALL_TOOLS})

# 远程调用工具接口
@app.route("/tools/call", methods=["POST"])
def call_tool():
    data = request.get_json()
    tool_name = data.get("tool_name")
    arguments = data.get("arguments", {})
    if tool_name not in TOOL_MAP:
        return jsonify({"error": f"工具{tool_name}不存在"}), 400
    func = TOOL_MAP[tool_name]
    result = func(**arguments)
    return jsonify({"result": result})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=9000, debug=False)
