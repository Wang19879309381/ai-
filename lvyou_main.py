embeddings=OllamaEmbeddings(model="bge-m3:latest",base_url='http://localhost:11434')
import os
import json
from datetime import datetime,timedelta
from dotenv import load_dotenv
from langchain_ollama import OllamaLLM,OllamaEmbeddings
from typing import TypedDict,Annotated
from langgraph.graph import StateGraph,START,END
from langgraph.graph.message import add_messages
from langchain_community.vectorstores import FAISS
# MCP配置延迟导入，避免导入时立即连接
# from langchain_mcp_adapters.client import MultiServerMCPClient
# 改为在函数内部延迟导入
from prompt import REFINE_PROMPT_TEMPLATE

#KEY
load_dotenv()
GAODE_API_KEY=os.getenv("GAODE_API_KEY")

#创建语言模型实例
llm=OllamaLLM(model="qwen3:0.6b",base_url="http://localhost:11434")

#加载FAISS向量库
embeddings=OllamaEmbeddings(model="bge-m3:latest",base_url='http://localhost:11434')
BASE_DIR=os.path.dirname(os.path.abspath(__file__))
FAISS_INDEX_PATH=os.path.join(BASE_DIR,"faiss","lvyou")
db=FAISS.load_local(FAISS_INDEX_PATH,embeddings,allow_dangerous_deserialization=True)

#配置mcp
MCP_CONFIG={
     #高德地图
     "amap":{
          "url": f"https://mcp.amap.com/sse?key={GAODE_API_KEY}",
          "transport": "sse"
     }
}

#LangGraph代码如下

#定义状态
class State(TypedDict):
    #用户输入
    messages: Annotated[list,add_messages]
    destination: str    #目的地
    days:        int    #天数
    budget:      str    #预算
    travelers:   str    #人群（亲子/情侣）
    preference:  str    #偏好
    time_input:  str    #原始时间输入（如“下周”）

    #解析后
    travel_dates:list   #解析后的具体日期
    parsed_time:str    #解析说明

    #RAG层
    rag_context: str    #本地知识库检索结果

    #MCP实时层
    weather_raw: dict   #高德原始天气数据
    weather_by_day:dict #按天绑定的天气
    poi_list:    list   #景点列表
    food_list:   list   #美食列表
    hotels:      list   #酒店列表

    #骨架层
    skeleton:    list   #结构化骨架

    #输出层
    plan:        str    #最终行程文本
    steps:       list   #执行步骤日志

#辅助层函数
def _extract_json(result) -> dict:
    """从MCP结果中提取JSON数据"""
    try:
        return json.loads(result.content[0].text)
    except Exception:
        return {"raw": str(result)}
    
def _format_pois(data: dict, max_items: int = 8) -> list:
    """格式化POI为结构化列表"""
    pois = data.get("pois", [])
    result = []
    for poi in pois[:max_items]:
        result.append({
            "name": poi.get("name", "未知"),
            "address": poi.get("address", "未知地址"),
            "location": poi.get("location", ""),
            "type": poi.get("type", ""),
            "tel": poi.get("tel", ""),
            "rating": poi.get("biz_ext", {}).get("rating", "")
        })
    return result

def _format_foods(data: dict, max_items: int = 6) -> list:
    """格式化美食POI"""
    pois = data.get("pois", [])
    result = []
    for poi in pois[:max_items]:
        result.append({
            "name": poi.get("name", "未知"),
            "address": poi.get("address", "未知地址"),
            "location": poi.get("location", ""),
            "type": poi.get("type", ""),
            "tel": poi.get("tel", ""),
            "rating": poi.get("biz_ext", {}).get("rating", "")
        })
    return result

def _parse_time_input(time_input: str, days: int) -> tuple:
    """解析用户时间输入为具体日期列表（如"下周"→[2026-06-09, ...]）"""
    today = datetime.now()
    today_str = today.strftime("%Y-%m-%d")
    weekday_map = {1:"周一",2:"周二",3:"周三",4:"周四",5:"周五",6:"周六",7:"周日"}
    
    # 解析起始日期
    if "下周" in time_input or "下星期" in time_input:
        # 下周一
        days_until_monday = (7 - today.weekday()) % 7
        if days_until_monday == 0:
            days_until_monday = 7
        start = today + timedelta(days=days_until_monday)
        parsed = f"下周一开始({start.strftime('%m月%d日')})"
        
    elif "下下周" in time_input:
        days_until_monday = (7 - today.weekday()) % 7 + 7
        start = today + timedelta(days=days_until_monday)
        parsed = f"下下周一开始({start.strftime('%m月%d日')})"
        
    elif "这周末" in time_input or "本周" in time_input:
        days_until_sat = (5 - today.weekday()) % 7
        if days_until_sat == 0 and today.weekday() != 5:
            days_until_sat = 7
        start = today + timedelta(days=days_until_sat)
        parsed = f"本周六开始({start.strftime('%m月%d日')})"
        
    elif "明天" in time_input:
        start = today + timedelta(days=1)
        parsed = f"明天({start.strftime('%m月%d日')})"
        
    elif "后天" in time_input:
        start = today + timedelta(days=2)
        parsed = f"后天({start.strftime('%m月%d日')})"
        
    elif "今天" in time_input:
        start = today
        parsed = f"今天({start.strftime('%m月%d日')})"
        
    else:
        # 默认明天
        start = today + timedelta(days=1)
        parsed = f"明天({start.strftime('%m月%d日')})"
    
    # 生成日期列表
    dates = []
    for i in range(days):
        d = start + timedelta(days=i)
        dates.append({
            "date": d.strftime("%Y-%m-%d"),
            "display": d.strftime("%m月%d日"),
            "weekday": weekday_map.get(d.isoweekday(), "未知"),
            "weekday_num": d.isoweekday()
        })
    
    return dates, parsed, today_str

def _bind_weather_to_dates(weather_raw: dict, dates: list) -> dict:
    """将高德天气数据绑定到具体日期"""
    weather_by_day = {}
    # 高德天气数据直接在 forecasts 数组中
    forecasts = weather_raw.get("forecasts", [])
    
    # 创建一个日期到天气的映射
    date_weather_map = {}
    for forecast in forecasts:
        # 尝试从 casts 获取，或直接从 forecast 获取
        casts = forecast.get("casts", [forecast])
        for cast in casts:
            cast_date = cast.get("date", "")
            if cast_date:
                date_weather_map[cast_date] = cast
    
    for d_info in dates:
        target_date = d_info["date"]
        found = date_weather_map.get(target_date)
        
        if found:
            # 温度字段可能是 daytemp_float 或 daytemp
            daytemp_val = found.get("daytemp_float", found.get("daytemp", "?"))
            nighttemp_val = found.get("nighttemp_float", found.get("nighttemp", "?"))
            # 如果是字符串但包含数字，尝试转换
            try:
                daytemp_str = str(int(float(daytemp_val))) if daytemp_val not in ["?", None, ""] else "?"
            except:
                daytemp_str = str(daytemp_val) if daytemp_val else "?"
            try:
                nighttemp_str = str(int(float(nighttemp_val))) if nighttemp_val not in ["?", None, ""] else "?"
            except:
                nighttemp_str = str(nighttemp_val) if nighttemp_val else "?"
            
            weather_by_day[target_date] = {
                "date": target_date,
                "display": d_info["display"],
                "weekday": d_info["weekday"],
                "dayweather": found.get("dayweather", "未知"),
                "nightweather": found.get("nightweather", "未知"),
                "daytemp": daytemp_str,
                "nighttemp": nighttemp_str,
                "daywind": found.get("daywind", "未知"),
                "daypower": found.get("daypower", ""),
                "is_rainy": any(w in found.get("dayweather", "") 
                               for w in ["雨", "阵雨", "雷阵雨", "暴雨", "大雨"]),
                "is_hot": float(daytemp_val or 0) >= 35,
                "is_cold": float(daytemp_val or 30) <= 10
            }
        else:
            weather_by_day[target_date] = {
                "date": target_date,
                "display": d_info["display"],
                "weekday": d_info["weekday"],
                "dayweather": "数据暂不可用",
                "is_rainy": False,
                "is_hot": False,
                "is_cold": False
            }
    
    return weather_by_day

def _get_weather_emoji(weather: str) -> str:
    """天气表情映射"""
    if "晴" in weather:
        return "☀️"
    elif "多云" in weather or "阴" in weather:
        return "⛅"
    elif "雨" in weather:
        return "🌧️"
    elif "雪" in weather:
        return "❄️"
    elif "雾" in weather or "霾" in weather:
        return "🌫️"
    else:
        return "🌤️"



#节点函数
def parse_request_node(state: State):
    """
    需求解析节点
    功能：结构化用户输入，解析模糊时间为具体日期
    """
    time_input = state.get("time_input", "明天")
    days = state["days"]
    
    dates, parsed, today_str = _parse_time_input(time_input, days)
    
    state["travel_dates"] = dates
    state["parsed_time"] = parsed
    state["steps"] = [f"✓ 解析需求：计划{parsed}出发，共{days}天"]
    
    return state

def rag_retrieve_node(state: State):
    """
    RAG检索节点
    功能：多路召回本地知识库的软经验
    检索策略：人群+目的地、偏好+目的地、避坑指南
    """
    destination = state["destination"]
    travelers = state["travelers"]
    preference = state["preference"]
    
    queries = [
        f"{destination} {travelers} 旅游攻略 路线",
        f"{destination} {travelers} 美食推荐 餐厅",
        f"{destination} 避坑指南 注意事项",
        f"{destination} {preference} 玩法 推荐",
    ]
    
    all_contexts = []
    for q in queries:
        docs = db.similarity_search(q, k=2)
        for doc in docs:
            all_contexts.append(f"【检索：{q}】\n{doc.page_content}")
    
    state["rag_context"] = "\n\n---\n\n".join(all_contexts)
    state["steps"].append(f"✓ RAG检索：召回{len(all_contexts)}条知识")
    
    return state

async def get_weather_node(state: State):
    """
    MCP天气节点
    功能：获取15天预报，并按travel_dates绑定到具体日期
    """
    destination = state["destination"]
    
    try:
        url = f"https://mcp.amap.com/sse?key={GAODE_API_KEY}"
        
        from mcp import ClientSession
        from mcp.client.sse import sse_client
        
        async with sse_client(url, timeout=30) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                
                result = await session.call_tool(
                    name="maps_weather", 
                    arguments={"city": destination}
                )
                
                # 解析结果
                if result.content:
                    text = result.content[0].text
                    data = json.loads(text)
                    state["weather_raw"] = data
                    
                    # 绑定到具体日期
                    dates = state.get("travel_dates", [])
                    if dates:
                        state["weather_by_day"] = _bind_weather_to_dates(data, dates)
                        
                        # 生成天气摘要
                        summary = []
                        for d in dates:
                            w = state["weather_by_day"].get(d["date"], {})
                            emoji = _get_weather_emoji(w.get("dayweather", ""))
                            summary.append(
                                f"{d['display']}({d['weekday']}) {emoji} {w.get('dayweather','未知')} "
                                f"{w.get('nighttemp','?')}~{w.get('daytemp','?')}°C"
                            )
                        state["steps"].append(
                            f"✓ 天气查询：{destination} | {' | '.join(summary)}"
                        )
                    else:
                        state["steps"].append("✓ 天气查询：已获取但未绑定日期")
                else:
                    state["weather_raw"] = {}
                    state["weather_by_day"] = {}
                    state["steps"].append("✗ 天气：未获取到数据")
                        
    except Exception as e:
        state["weather_raw"] = {}
        state["weather_by_day"] = {}
        state["steps"].append(f"✗ 天气异常: {str(e)}")
    
    return state

async def get_pois_node(state: State):
    """
    MCP景点节点
    功能：按主题分批搜索景点，获取结构化POI数据
    """
    destination = state["destination"]
    days = state["days"]
    
    try:
        url = f"https://mcp.amap.com/sse?key={GAODE_API_KEY}"
        
        from mcp import ClientSession
        from mcp.client.sse import sse_client
        
        async with sse_client(url, timeout=30) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                
                # 按主题分批搜索，确保多样性
                themes = ["著名景点 地标", "文化 历史 古迹", "休闲 公园 自然", "购物 商业区"]
                all_pois = []
                seen_names = set()
                
                for theme in themes[:days+1]:
                    result = await session.call_tool(
                        name="maps_text_search", 
                        arguments={
                            "keywords": f"{destination} {theme}",
                            "city": destination,
                            "offset": 5
                        }
                    )
                    
                    if result.content:
                        text = result.content[0].text
                        data = json.loads(text)
                        pois = _format_pois(data, max_items=5)
                        
                        for p in pois:
                            if p["name"] not in seen_names:
                                seen_names.add(p["name"])
                                all_pois.append(p)
                
                state["poi_list"] = all_pois
                state["steps"].append(f"✓ 景点搜索：获取{len(all_pois)}个不重复景点")
                        
    except Exception as e:
        state["poi_list"] = []
        state["steps"].append(f"✗ 景点异常: {str(e)}")
    
    return state

async def get_food_node(state: State):
    """
    MCP美食节点
    功能：借鉴food.py，先geo编码获取坐标，再周边搜索美食
    """
    destination = state["destination"]
    
    try:
        url = f"https://mcp.amap.com/sse?key={GAODE_API_KEY}"
        
        from mcp import ClientSession
        from mcp.client.sse import sse_client
        
        async with sse_client(url, timeout=30) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                
                # Step1: 获取城市中心坐标
                geo_result = await session.call_tool(
                    name="maps_geo", 
                    arguments={"address": destination}
                )
                
                if not geo_result.content:
                    state["food_list"] = []
                    state["steps"].append("✗ 美食：地理编码失败，无法获取坐标")
                    return state
                
                geo_text = geo_result.content[0].text
                geo_data = json.loads(geo_text)
                
                # 兼容两种返回格式
                location = (geo_data.get("geocodes", [{}])[0].get("location") 
                           or geo_data.get("results", [{}])[0].get("location", ""))
                
                if not location:
                    state["food_list"] = []
                    state["steps"].append("✗ 美食：地理编码失败，无法获取坐标")
                    return state
                
                # Step2: 周边美食搜索（借鉴food.py，半径3000米）
                around_result = await session.call_tool(
                    name="maps_around_search", 
                    arguments={
                        "location": location,
                        "keywords": "美食 餐厅",
                        "radius": "3000",
                        "offset": 10
                    }
                )
                
                if around_result.content:
                    around_text = around_result.content[0].text
                    around_data = json.loads(around_text)
                    foods = _format_foods(around_data, max_items=10)
                    
                    state["food_list"] = foods
                    state["steps"].append(f"✓ 美食搜索：{destination}周边找到{len(foods)}家餐厅")
                else:
                    state["food_list"] = []
                    state["steps"].append("✗ 美食：未获取到数据")
                        
    except Exception as e:
        state["food_list"] = []
        state["steps"].append(f"✗ 美食异常: {str(e)}")
    
    return state

async def get_hotel_node(state: State):
    """
    MCP酒店节点
    功能：根据预算档次搜索酒店，返回结构化数据
    """
    destination = state["destination"]
    budget = state["budget"]
    
    try:
        url = f"https://mcp.amap.com/sse?key={GAODE_API_KEY}"
        
        from mcp import ClientSession
        from mcp.client.sse import sse_client
        
        async with sse_client(url, timeout=30) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                
                # 预算映射
                budget_map = {
                    "低": "经济型酒店 快捷酒店 青年旅舍",
                    "中等": "舒适型酒店 商务酒店 精品酒店",
                    "高": "豪华酒店 五星级酒店 度假村"
                }
                budget_key = "中等"
                for key in budget_map:
                    if key in budget:
                        budget_key = key
                        break
                
                result = await session.call_tool(
                    name="maps_text_search", 
                    arguments={
                        "keywords": f"{destination} {budget_map[budget_key]}",
                        "city": destination,
                        "offset": 6
                    }
                )
                
                if result.content:
                    text = result.content[0].text
                    data = json.loads(text)
                    hotels = _format_pois(data, max_items=6)
                    
                    state["hotels"] = hotels
                    state["steps"].append(f"✓ 酒店搜索：{budget_key}预算，找到{len(hotels)}家")
                else:
                    state["hotels"] = []
                    state["steps"].append("✗ 酒店：未获取到数据")
                        
    except Exception as e:
        state["hotels"] = []
        state["steps"].append(f"✗ 酒店异常: {str(e)}")
    
    return state

def skeleton_node(state: State):
    """
    骨架生成节点（纯逻辑，无LLM）
    功能：根据天气、POI、美食、酒店，生成按天绑定的结构化骨架
    """
    dates = state.get("travel_dates", [])
    weather_by_day = state.get("weather_by_day", {})
    pois = state.get("poi_list", [])
    foods = state.get("food_list", [])
    hotels = state.get("hotels", [])
    days = state["days"]
    preference = state.get("preference", "")
    
    skeleton = []
    poi_index = 0
    food_index = 0
    
    # 每日主题分配
    day_themes = ["城市地标", "文化探索", "休闲美食", "自然风光", "购物娱乐"]
    
    for i in range(days):
        if i >= len(dates):
            break
            
        date_info = dates[i]
        date_str = date_info["date"]
        weather = weather_by_day.get(date_str, {})
        
        # 根据天气调整主题
        theme = day_themes[i % len(day_themes)]
        if weather.get("is_rainy"):
            theme = "室内文化"  # 雨天改室内
        elif "美食" in preference and i == days - 1:
            theme = "美食探索"  # 最后一天美食
        
        # 分配景点（每天2-3个）
        day_pois = []
        num_pois = 2 if state["travelers"] in ["带父母"] else 3
        
        for _ in range(num_pois):
            if poi_index < len(pois):
                day_pois.append(pois[poi_index])
                poi_index += 1
        
        # 分配美食（每天2-3餐）
        day_foods = []
        num_meals = 3
        for _ in range(num_meals):
            if food_index < len(foods):
                day_foods.append(foods[food_index])
                food_index += 1
            else:
                food_index = 0  # 循环使用
                if foods:
                    day_foods.append(foods[0])
        
        # 酒店只在第一天分配
        day_hotel = hotels[0] if (i == 0 and hotels) else None
        
        skeleton.append({
            "day": i + 1,
            "date": date_str,
            "display_date": date_info["display"],
            "weekday": date_info["weekday"],
            "weather": weather,
            "theme": theme,
            "pois": day_pois,
            "foods": day_foods,
            "hotel": day_hotel
        })
    
    state["skeleton"] = skeleton
    state["steps"].append(f"✓ 骨架生成：{days}天行程骨架已构建")
    
    return state

def refine_node(state: State):
    """
    LLM精调节点
    功能：大模型根据骨架+用户画像+RAG经验+天气，生成精调行程
    """
    skeleton = state.get("skeleton", [])
    travelers = state["travelers"]
    budget = state["budget"]
    preference = state["preference"]
    rag_context = state.get("rag_context", "")
    destination = state["destination"]
    days=state['days']
    foods = state.get("food_list", [])
    
    # 构建骨架文本描述
    skeleton_text = []
    for day in skeleton:
        w = day["weather"]
        emoji = _get_weather_emoji(w.get("dayweather", ""))
        skeleton_text.append(
            f"Day{day['day']} {day['display_date']}({day['weekday']}) "
            f"{emoji} {w.get('dayweather','未知')} {w.get('nighttemp','?')}~{w.get('daytemp','?')}°C "
            f"主题：{day['theme']}\n"
            f"  景点：{', '.join([p['name'] for p in day['pois']])}\n"
            f"  美食：{', '.join([f['name'] for f in day['foods']])}\n"
            f"  酒店：{day['hotel']['name'] if day['hotel'] else '未分配'}"
        )
    
    # 天气驱动的调整建议
    weather_notes = []
    for day in skeleton:
        w = day["weather"]
        if w.get("is_rainy"):
            weather_notes.append(
                f"{day['display_date']}有雨，需将室外景点替换为室内（博物馆/商场/室内乐园）"
            )
        if w.get("is_hot"):
            weather_notes.append(
                f"{day['display_date']}高温{w.get('daytemp')}°C，中午安排室内休息"
            )
    
    # 构建日期-天气表格
    date_weather_lines = []
    for day in skeleton:
        w = day["weather"]
        emoji = _get_weather_emoji(w.get("dayweather", ""))
        date_weather_lines.append(
            f"• {day['display_date']}({day['weekday']}) {emoji} {w.get('dayweather','未知')} "
            f"{w.get('nighttemp','?')}~{w.get('daytemp','?')}°C"
        )
    date_weather_table = "\n".join(date_weather_lines)
    
    # 提取每日数据的辅助函数
    def get_poi_info(skel_day, idx, default="暂无"):
        pois = skel_day.get("pois", [])
        if idx < len(pois):
            p = pois[idx]
            return {"name": p.get("name", default), "rating": p.get("rating", "暂无"),
                    "address": p.get("address", default), "type": p.get("type", default), "tel": p.get("tel", "暂无")}
        return {"name": default, "rating": "暂无", "address": default, "type": default, "tel": "暂无"}
    
    def get_food_info(skel_day, idx, default="暂无"):
        foods_list = skel_day.get("foods", [])
        if idx < len(foods_list):
            f = foods_list[idx]
            return {"name": f.get("name", default), "rating": f.get("rating", "暂无"),
                    "address": f.get("address", default), "type": f.get("type", default), "tel": f.get("tel", "暂无")}
        return {"name": default, "rating": "暂无", "address": default, "type": default, "tel": "暂无"}
    
    def get_hotel_info(skel_day, default="暂无"):
        h = skel_day.get("hotel")
        if h:
            return {"name": h.get("name", default), "rating": h.get("rating", "暂无"),
                    "address": h.get("address", default), "type": h.get("type", default), "tel": h.get("tel", "暂无")}
        return {"name": default, "rating": "暂无", "address": default, "type": default, "tel": "暂无"}
    
    # Day 1-3 数据提取
    day_data = []
    for i in range(3):
        if i < len(skeleton):
            skel_day = skeleton[i]
            w = skel_day["weather"]
            day_w = {
                "date": skel_day.get("display_date", ""), "weekday": skel_day.get("weekday", ""),
                "weather": w.get("dayweather", "未知"), "temp": f"{w.get('nighttemp','?')}~{w.get('daytemp','?')}°C",
                "wind": f"{w.get('daywind','')} {w.get('daypower','')}".strip(),
                "is_rainy": w.get("is_rainy", False), "is_hot": w.get("is_hot", False),
                "weather_emoji": _get_weather_emoji(w.get("dayweather", "")),
                "tip": "适合出行" if not w.get("is_rainy") and not w.get("is_hot") else ("有雨注意带伞☂️" if w.get("is_rainy") else "高温注意防暑🧴"),
            }
            day_data.append({
                "w": day_w,
                "morning_poi": get_poi_info(skel_day, 0),
                "afternoon_poi": get_poi_info(skel_day, 1),
                "lunch_food": get_food_info(skel_day, 0),
                "dinner_food": get_food_info(skel_day, 1),
                "hotel": get_hotel_info(skel_day),
            })
        else:
            day_data.append({"w": {"date":"","weekday":"","weather":"未知","temp":"?°C","wind":"","weather_emoji":"","tip":"待定"},
                "morning_poi": {"name":"待定","rating":"暂无","address":"待定","type":"待定","tel":"暂无"},
                "afternoon_poi": {"name":"待定","rating":"暂无","address":"待定","type":"待定","tel":"暂无"},
                "lunch_food": {"name":"待定","rating":"暂无","address":"待定","type":"待定","tel":"暂无"},
                "dinner_food": {"name":"待定","rating":"暂无","address":"待定","type":"待定","tel":"暂无"},
                "hotel": {"name":"待定","rating":"暂无","address":"待定","type":"待定","tel":"暂无"}})

    # 构建MCP数据列表（供LLM自主选择）
    poi_list = "\n".join([
        f"- {p.get('name','未知')} | 评分:{p.get('rating','暂无')} | 类型:{p.get('type','未知')} | 地址:{p.get('address','未知')} | 电话:{p.get('tel','暂无')}"
        for p in state.get("poi_list", [])[:10]
    ]) if state.get("poi_list") else "暂无景点数据"
    
    food_list = "\n".join([
        f"- {f.get('name','未知')} | 评分:{f.get('rating','暂无')} | 类型:{f.get('type','未知')} | 地址:{f.get('address','未知')} | 人均:待定"
        for f in foods[:10]
    ]) if foods else "暂无美食数据"
    
    hotel_list = "\n".join([
        f"- {h.get('name','未知')} | 评分:{h.get('rating','暂无')} | 类型:{h.get('type','未知')} | 地址:{h.get('address','未知')}"
        for h in state.get("hotels", [])[:5]
    ]) if state.get("hotels") else "暂无酒店数据"
    
    # 构建prompt参数字典（精简版）
    prompt_params = {
        # 基础信息
        "destination": destination, "travelers": travelers, "budget": budget, 
        "preference": preference, "days": days,
        "current_date": datetime.now().strftime("%Y-%m-%d"),
        "current_weekday": ["周一","周二","周三","周四","周五","周六","周日"][datetime.now().weekday()],
        "user_time_input": state.get("parsed_time", ""),
        # 天气与行程
        "date_weather_table": date_weather_table,
        "skeleton": "\n\n".join(skeleton_text), 
        "rag_context": rag_context,
        # MCP数据（关键！让LLM自主选择）
        "poi_list": poi_list,
        "food_list": food_list,
        "hotel_list": hotel_list,
        # 辅助信息
        "weather_summary": "; ".join(weather_notes) if weather_notes else "天气总体适宜",
    }
    
    prompt = REFINE_PROMPT_TEMPLATE.format(**prompt_params)
    res = llm.invoke(prompt)
    state["plan"] = res
    state["steps"].append("✓ LLM精调：行程已根据天气/人群/预算优化")
    
    return state

def format_node(state: State):
    """
    格式化节点
    功能：最终输出格式化（可扩展为HTML/Markdown/JSON）
    """
    plan = state.get("plan", "")
    steps = state.get("steps", [])
    
    # 添加执行流程摘要到输出头部
    header = "\n".join(["=" * 50, "📋 行程生成流程", "=" * 50] + 
                         [f"  {s}" for s in steps] + 
                         ["=" * 50, ""])
    
    state["plan"] = header + "\n\n" + plan
    state["steps"].append("✓ 格式化输出：行程单已生成")
    
    return state

#构建LangGraph的工作流
workflow = StateGraph(State)

# 添加节点
workflow.add_node("parse", parse_request_node)
workflow.add_node("rag", rag_retrieve_node)
workflow.add_node("weather", get_weather_node)
workflow.add_node("pois", get_pois_node)
workflow.add_node("food", get_food_node)
workflow.add_node("hotel", get_hotel_node)
workflow.add_node("skeleton_gen", skeleton_node)
workflow.add_node("refine", refine_node)
workflow.add_node("format", format_node)

#连边
workflow.add_edge(START, "parse")
workflow.add_edge("parse", "rag")

workflow.add_edge("rag", "weather")
workflow.add_edge("weather", "pois")
workflow.add_edge("pois", "food")
workflow.add_edge("food", "hotel")

workflow.add_edge("hotel", "skeleton_gen")

workflow.add_edge("skeleton_gen", "refine")
workflow.add_edge("refine", "format")
workflow.add_edge("format", END)

#编译
app = workflow.compile()

#主程序
async def main():
    print("=" * 60)
    print("  🗺️  智能旅游规划助手")
    print("  输入 q 随时退出")
    print("=" * 60)
    
    while True:
        print("\\n" + "—" * 40)
        
        city = input("📍 目的地城市：")
        if city.strip().lower() == "q":
            print("\\n感谢使用，再见！")
            break
            
        day = int(input("📅 游玩天数："))
        time_input = input("⏰ 什么时候去？（下周/明天/后天/这周末）：")
        budget = input("💰 预算(高/中等/低)：")
        people = input("👥 出行人群(单人/亲子/带父母/情侣)：")
        like = input("✨ 游玩偏好（美食/文化/自然/购物）：")
        
        input_state = {
            "messages": [],
            "destination": city.strip(),
            "days": day,
            "budget": budget + "预算",
            "travelers": people + "出行",
            "preference": like,
            "time_input": time_input,
            "travel_dates": [],
            "parsed_time": "",
            "rag_context": "",
            "weather_raw": {},
            "weather_by_day": {},
            "poi_list": [],
            "food_list": [],
            "hotels": [],
            "skeleton": [],
            "plan": "",
            "steps": []
        }
        
        print("\\n🔍 正在规划行程，请稍候...")
        result = await app.ainvoke(input_state)
        
        # 输出
        print("\\n" + "=" * 60)
        print(result["plan"])
        print("=" * 60)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
