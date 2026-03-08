import akshare as ak
import pandas as pd
import requests
import json
import os
import time

# --- 环境配置 ---
V_MODEL = "qwen2.5:14b-instruct"    # 观察员：语义总结快
M_MODEL = "deepseek-r1:8b"         # 历史学家 & 策略家：深度推理强
C_MODEL = "qwen2.5:14b-instruct"    # 决策官：逻辑严密
OLLAMA_URL = "http://localhost:11434/api/generate"
CONFIG_FILE = "alignment_config.json"

def call_ollama(model, prompt):
    payload = {"model": model, "prompt": prompt, "stream": False}
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=120)
        return response.json().get('response', "")
    except Exception as e:
        return f"连接失败: {e}"

class MultiAgentWorldModel:
    def __init__(self, industry):
        self.industry = industry
        self.raw_data = ""
        self.historical_context = ""
        self.narrative_logic = ""
        self.sector_name = ""

    # 1. 搜索与对齐板块
    def _initialize_sector(self):
        all_concepts = ak.stock_board_concept_name_em()
        matched = all_concepts[all_concepts['板块名称'].str.contains(self.industry)]
        if matched.empty: return False
        self.sector_name = matched.iloc[0]['板块名称']
        return True

    # Agent A: 视觉感知 (V-Module)
    def watcher_agent(self):
        print(f"👁️ [Watcher Agent] 正在扫描【{self.sector_name}】的实时量价与破局信号...")
        df = ak.stock_board_concept_cons_em(symbol=self.sector_name)
        # 取前20只活跃股进行深度扫描
        stocks = df[['名称', '代码', '最新价', '涨跌幅', '换手率', '成交额']].head(20).to_string()
        prompt = f"识别以下数据中‘叙事破局’的个股（特征：换手率异常、股价领先大盘、量能突变）：\n{stocks}"
        self.raw_data = call_ollama(V_MODEL, prompt)

    # Agent B: 历史对齐 (M-Module / Historian)
    def historian_agent(self):
        print(f"📚 [Historian Agent] 正在调取‘十五五’历史经验库进行时空对齐...")
        with open(CONFIG_FILE, 'r') as f:
            config = json.load(f)
        exp = config['sectors'].get(self.industry, config['sectors'].get(self.sector_name, {}))
        
        prompt = f"""
        基于历史对齐经验：{json.dumps(exp, ensure_ascii=False)}
        当前观察到的市场状态：{self.raw_data}
        任务：类比 2019 特斯拉或 2023 算力周期，推演当前行业处于‘渗透率 1%-10% 的爆发期’还是‘10% 之后的兑现期’？
        """
        self.historical_context = call_ollama(M_MODEL, prompt)

    # Agent C: 叙事策略 (M-Module / Strategist)
    def strategist_agent(self):
        print(f"🧠 [Strategist Agent] 应用邹佩轩《叙事经济学》框架分析空间天花板...")
        prompt = f"""
        作为顶级策略家，请基于以下输入进行推演：
        1. 空间叙事：忽略 PEG [cite: 73]。基于行业空间反推天花板高度 $m$。
        2. 瞬间捕捉：判断目前是“改变叙事的一瞬间”还是“漫长的兑现垃圾时间”？ [cite: 85, 93, 102]
        3. 反向估值：若按当前 PE，反算市场隐含的终局利润预期是否已达到物理极限？ 
        背景数据：{self.raw_data}
        历史背景：{self.historical_context}
        """
        self.narrative_logic = call_ollama(M_MODEL, prompt)

    # Agent D: 组合管理 (C-Module / Controller)
    def portfolio_manager_agent(self):
        print(f"⚖️ [Controller Agent] 正在权衡风险收益比，精选 5-8 只标的...")
        prompt = f"""
        汇总报告：
        感知状态：{self.raw_data}
        叙事推演：{self.narrative_logic}
        
        最终任务：
        1. 从名单中挑选 5-8 只符合“大叙事空间”且处于“叙事改变瞬间”的股票。
        2. 为每只个股标注其‘天花板溢价理由’。
        3. 剔除已进入‘兑现期’、超额收益已消失的标的。
        4. 给出最终建议，风格要激进且有前瞻性。
        """
        return call_ollama(C_MODEL, prompt)

def main():
    industry = input("请输入关注行业: ")
    ma = MultiAgentWorldModel(industry)
    if ma._initialize_sector():
        start = time.time()
        ma.watcher_agent()
        ma.historian_agent()
        ma.strategist_agent()
        result = ma.portfolio_manager_agent()
        
        print("\n" + "★"*30)
        print(f"🚀 【{ma.sector_name}】多智能体深度投研报告")
        print("★"*30)
        print(result)
        print(f"\n⌛ 全流程推演耗时: {int(time.time()-start)}s")

if __name__ == "__main__":
    main()