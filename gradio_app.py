"""
旅游Agent智能规划系统 - Gradio前端
基于 LangGraph + 高德地图MCP + RAG 知识库的智能旅游行程规划
"""

import mimetypes
import gradio as gr
import asyncio
import json
from datetime import datetime, timedelta

# 修复 Windows 下 MIME 类型识别问题
mimetypes.add_type('application/javascript', '.js')
mimetypes.add_type('application/javascript', '.mjs')
mimetypes.add_type('text/css', '.css')
mimetypes.add_type('image/svg+xml', '.svg')
mimetypes.add_type('application/wasm', '.wasm')

# 导入主程序模块
from lvyou_main import app as langgraph_app, State
print(f"[DEBUG] langgraph_app type: {type(langgraph_app)}")
print(f"[DEBUG] State type: {type(State)}")

# 设置中文字体支持
THEME = gr.themes.Soft(
    primary_hue="teal",
    secondary_hue="amber",
    neutral_hue="slate",
    font=["Microsoft YaHei", "Arial", "sans-serif"]
)

def calculate_dates(time_input: str) -> tuple:
    """
    计算出发日期
    time_input: 明天/后天/这周末/具体日期
    """
    today = datetime.now()
    
    if time_input == "明天":
        return (today + timedelta(days=1)).strftime("%m月%d日")
    elif time_input == "后天":
        return (today + timedelta(days=2)).strftime("%m月%d日")
    elif time_input == "这周末":
        days_until_saturday = (5 - today.weekday()) % 7
        if days_until_saturday == 0:
            days_until_saturday = 7
        return (today + timedelta(days=days_until_saturday)).strftime("%m月%d日")
    elif "/" in time_input:
        return time_input.replace("/", "月") + "日"
    else:
        return time_input


def parse_time_input(time_input: str) -> str:
    """解析时间输入，返回标准格式"""
    today = datetime.now()
    
    if time_input == "明天":
        target = today + timedelta(days=1)
        return f"计划明天({target.strftime('%m月%d日')})出发"
    elif time_input == "后天":
        target = today + timedelta(days=2)
        return f"计划后天({target.strftime('%m月%d日')})出发"
    elif time_input == "这周末":
        days_until_saturday = (5 - today.weekday()) % 7
        if days_until_saturday == 0:
            days_until_saturday = 7
        target = today + timedelta(days=days_until_saturday)
        return f"计划这周末({target.strftime('%m月%d日')})出发"
    else:
        return f"计划{time_input}出发"


async def generate_travel_plan(
    destination: str,
    days: int,
    time_input: str,
    budget: str,
    travelers: str,
    preference: list,
    progress=gr.Progress(track_tqdm=True)
):
    """
    生成旅游行程
    """
    # 解析出发时间
    departure_date = calculate_dates(time_input)
    
    # 将偏好列表转换为逗号分隔的字符串
    preference_str = ",".join(preference) if isinstance(preference, list) else str(preference)
    
    # 显示进度
    progress(0.1, desc="📝 正在解析需求...")
    
    # 构建状态 - 添加messages字段（LangGraph必需）
    state = State(
        messages=[],
        destination=destination,
        days=days,
        time_input=parse_time_input(time_input),
        budget=budget,
        travelers=travelers,
        preference=preference_str,
        departure_date=departure_date,
        # 初始化其他必填字段
        travel_dates=[],
        parsed_time="",
        rag_context="",
        weather_raw={},
        weather_by_day={},
        poi_list=[],
        food_list=[],
        hotels=[],
        skeleton=[],
        plan="",
        steps=[]
    )
    
    try:
        progress(0.2, desc="🔍 正在查询天气...")
        
        # 运行图
        progress(0.3, desc="📍 正在搜索景点...")
        result = await langgraph_app.ainvoke(state)
        
        progress(0.9, desc="✨ 正在生成行程...")
        plan = result.get("plan", "生成失败，请重试")
        
        progress(1.0, desc="✅ 完成！")
        return plan
        
    except Exception as e:
        return f"❌ 生成失败：{str(e)}\n\n请检查：\n1. Ollama 服务是否运行\n2. 高德 API Key 是否有效\n3. 网络连接是否正常"


# 创建 Gradio 界面
def create_ui():
    """创建旅游Agent前端界面"""
    
    with gr.Blocks(
        title="Travel Agent System",
        css="""
        .main-header {
            text-align: center;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border-radius: 12px;
            margin-bottom: 20px;
        }
        """
    ) as app:
        
        # 标题区域
        gr.HTML("""
        <div class="main-header">
            <h1>🌍 旅游Agent智能规划系统</h1>
            <p>基于 AI + 高德地图MCP + RAG 知识库的智能行程规划</p>
            <div style="margin-top: 15px;">
                <span class="feature-badge">🗺️ 智能景点</span>
                <span class="feature-badge">🌤️ 实时天气</span>
                <span class="feature-badge">🍜 美食推荐</span>
                <span class="feature-badge">🏨 酒店搜索</span>
                <span class="feature-badge">💰 预算优化</span>
            </div>
        </div>
        """)
        
        # 主要内容区域 - 左右布局
        with gr.Row():
            # 左侧：输入表单
            with gr.Column(scale=1):
                gr.HTML("""
                <div style="background: #f8f9fa; padding: 20px; border-radius: 12px; margin-bottom: 15px;">
                    <h3 style="margin-top: 0;">📝 行程规划</h3>
                    <p style="color: #666; font-size: 0.9em;">填写您的旅行需求，AI将为您生成专属行程</p>
                </div>
                """)
                
                # 目的地
                destination = gr.Textbox(
                    label="🎯 目的地",
                    placeholder="请输入城市名称，如：北京、上海、成都",
                    value="北京",
                    info="支持中国各大城市"
                )
                
                # 天数
                days = gr.Slider(
                    minimum=1,
                    maximum=7,
                    value=3,
                    step=1,
                    label="📅 游玩天数",
                    info="建议 1-7 天",
                    interactive=True
                )
                
                # 出行时间
                time_input = gr.Dropdown(
                    choices=["明天", "后天", "这周末"],
                    value="后天",
                    label="⏰ 出发时间",
                    info="选择您的出发时间"
                )
                
                # 预算
                budget = gr.Radio(
                    choices=[
                        ("💰 高预算", "高"),
                        ("💵 中等预算", "中"),
                        ("💸 低预算", "低")
                    ],
                    value="高",
                    label="💰 预算等级",
                    info="根据预算推荐住宿和餐饮"
                )
                
                # 出行人群
                travelers = gr.Dropdown(
                    choices=["单人", "情侣", "亲子", "带父母", "朋友", "商务"],
                    value="情侣",
                    label="👥 出行人群",
                    info="不同人群有不同的推荐偏好"
                )
                
                # 游玩偏好
                preference = gr.CheckboxGroup(
                    choices=[
                        ("🏛️ 文化", "文化"),
                        ("🏞️ 自然", "自然"),
                        ("🍜 美食", "美食"),
                        ("🛍️ 购物", "购物"),
                        ("🎢 娱乐", "娱乐")
                    ],
                    value=["文化"],
                    label="✨ 游玩偏好",
                    info="可多选"
                )
                
                # 生成按钮
                generate_btn = gr.Button(
                    "🚀 开始规划行程",
                    variant="primary",
                    size="lg"
                )
                
                gr.HTML("""
                <div style="margin-top: 20px; padding: 15px; background: #fff3cd; border-radius: 8px; font-size: 0.85em;">
                    <b>💡 提示：</b>首次生成可能需要 1-2 分钟，请耐心等待...
                </div>
                """)
            
            # 右侧：输出结果
            with gr.Column(scale=2):
                gr.HTML("""
                <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 15px; border-radius: 12px; margin-bottom: 15px;">
                    <h3 style="color: white; margin: 0;">📋 行程规划结果</h3>
                </div>
                """)
                
                output = gr.Markdown(
                    value="## 🌍 等待生成行程...\n\n请在左侧填写您的旅行需求，然后点击 **开始规划行程** 按钮",
                    elem_id="output-box"
                )
                
                # 状态显示
                status = gr.HTML("")
        
        # 事件绑定
        generate_btn.click(
            fn=generate_travel_plan,
            inputs=[destination, days, time_input, budget, travelers, preference],
            outputs=output,
            show_progress=True
        )
        
        # 示例输入
        gr.Examples(
            examples=[
                ["北京", 3, "后天", "高", "情侣", ["文化"]],
                ["成都", 4, "这周末", "中", "亲子", ["美食", "自然"]],
                ["上海", 2, "明天", "低", "朋友", ["购物", "娱乐"]],
            ],
            inputs=[destination, days, time_input, budget, travelers, preference],
            label="💡 示例查询"
        )
        
        # 底部信息
        gr.HTML("""
        <div style="text-align: center; margin-top: 30px; padding: 20px; color: #888;">
            <p>Powered by <b>LangGraph</b> + <b>高德地图MCP</b> + <b>RAG知识库</b> + <b>Gradio</b></p>
            <p style="font-size: 0.8em;">旅游Agent智能规划系统 v1.0</p>
        </div>
        """)
    
    return app


def find_available_port(start_port=7890, max_attempts=10):
    """查找可用端口"""
    import socket
    for port in range(start_port, start_port + max_attempts):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(('localhost', port))
                return port
        except OSError:
            continue
    return start_port

# 启动应用
if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    
    available_port = find_available_port(7890)
    print(f"[INFO] Starting Travel Agent System...")
    print(f"[INFO] Access URL: http://localhost:{available_port}")
    
    app = create_ui()
    app.launch(
        server_name="0.0.0.0",
        server_port=available_port,
        share=False,
        inbrowser=True
    )
