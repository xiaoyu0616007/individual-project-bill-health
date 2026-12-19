# -*- coding: utf-8 -*-
"""
家庭日常开销体检：基于账单可视化的个人与家庭理财辅助工具
流程：上传账单（微信/支付宝官方导出或样例） -> 解析 -> 分类汇总 -> 环比异常检测
      -> 4 张 Plotly 图表 -> 大语言模型体检报告（无 key 时回退纯统计模板）
隐私：原始账单文件不落盘；仅日期/分类/金额三个匿名字段存本地 SQLite，可一键清除。
"""
import os
import sqlite3
import tempfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from bill_parser import parse_bill

st.set_page_config(page_title="家庭日常开销体检", page_icon="🩺", layout="wide")

DATA_DIR = Path(__file__).parent / "data"
FALLBACK_REPORT = None  # 无 AI key 时的纯统计模板报告在 build_fallback() 中生成


# ---------------------------------------------------------------- 统计
def summarize(df: pd.DataFrame):
    monthly = df.groupby("月份")["金额"].sum()
    cat_month = df.pivot_table(index="交易分类", columns="月份", values="金额", aggfunc="sum").fillna(0)
    if len(cat_month.columns) >= 2:
        last, prev = cat_month.columns[-1], cat_month.columns[-2]
        mom = (cat_month[last] - cat_month[prev]).sort_values(ascending=False)
    else:
        last, prev, mom = cat_month.columns[-1], None, pd.Series(dtype=float)
    return monthly, cat_month, mom, last, prev


# ---------------------------------------------------------------- 匿名存储（三字段、可一键清除）
def get_db_path() -> str:
    if "db_path" not in st.session_state:
        st.session_state.db_path = os.path.join(tempfile.gettempdir(), f"bill_health_{os.getpid()}.db")
    return st.session_state.db_path


def save_anonymous(df: pd.DataFrame):
    conn = sqlite3.connect(get_db_path())
    conn.execute(
        "CREATE TABLE IF NOT EXISTS anon (d TEXT, cat TEXT, amt REAL)"
    )
    conn.execute("DELETE FROM anon")
    conn.executemany(
        "INSERT INTO anon VALUES (?,?,?)",
        zip(df["交易时间"].dt.strftime("%Y-%m-%d"), df["交易分类"], df["金额"]),
    )
    conn.commit()
    conn.close()


def clear_db():
    path = get_db_path()
    if os.path.exists(path):
        os.remove(path)
    st.session_state.pop("db_path", None)


# ---------------------------------------------------------------- 图表
def make_charts(monthly, cat_month, mom, last, prev, flow: str = "expense"):
    label = "收入" if flow == "income" else "开销"
    figs = []
    figs.append(px.line(monthly.reset_index(), x="月份", y="金额", markers=True,
                        title=f"月度{label}走势（元）").update_xaxes(type="category"))
    top = cat_month[last].sort_values(ascending=False).head(6)
    figs.append(px.bar(top.reset_index(), x=last, y="交易分类", orientation="h",
                       title=f"{last} 分类{label} TOP6（元）").update_yaxes(autorange="reversed"))
    figs.append(px.pie(names=top.index, values=top.values, title=f"{last} {label}结构"))
    if prev is not None and len(mom[mom > 0]) > 0:
        surge = mom[mom > 0].head(3).rename("环比增加（元）").reset_index()
        surge_title = (f"环比增加项 TOP3（{last} vs {prev}）" if flow == "income"
                       else f"环比激增项 TOP3（{last} vs {prev}）")
        figs.append(px.bar(surge, x="环比增加（元）", y="交易分类", orientation="h",
                           title=surge_title).update_yaxes(autorange="reversed"))
    else:
        surge = None
    return figs, surge


# ---------------------------------------------------------------- AI 报告
def build_stats(monthly, cat_month, mom, flow: str = "expense"):
    total_key = "近几个月总收入" if flow == "income" else "近几个月总开销"
    return {
        total_key: monthly.round(2).to_dict(),
        "最近月分类明细": cat_month.iloc[:, -1].round(2).to_dict(),
        "环比变化": mom.round(2).to_dict(),
    }


def llm_report(stats, flow: str = "expense") -> str | None:
    key = os.getenv("DEEPSEEK_API_KEY")
    if not key:
        try:
            key = st.secrets.get("DEEPSEEK_API_KEY", None)
        except Exception:
            key = None
    if not key:
        return None
    try:
        from openai import OpenAI
        if flow == "income":
            prompt = f"""
你是一位面向社区家庭的理财科普助手。下面是一位用户的家庭月度收入统计（金额单位：元，已脱敏）：
{stats}
请输出一份大白话"收入体检报告"：
1. 一句话总结最近的整体收入情况；
2. 指出收入最多的 2 个分类和环比增长最大的分类，用生活化语言解释可能的原因（只做假设，不下结论）；
3. 给出 1-3 条具体、可执行的安排建议（如"收入稳定时先预留应急资金，再安排必要开支"）；
4. 最后提醒：本报告仅基于账单数据，不构成投资或消费承诺。
只依据上面给出的数字回答，不要编造额外数据。用中文。
"""
        else:
            prompt = f"""
你是一位面向社区家庭的理财科普助手。下面是一位用户的家庭月度开销统计（金额单位：元，已脱敏）：
{stats}
请输出一份大白话"开销体检报告"：
1. 一句话总结最近的整体情况；
2. 指出花得最多的 2 个分类和环比涨幅最大的分类，用生活化语言解释可能的原因（只做假设，不下结论）；
3. 给出 1-3 条具体、可执行的省钱建议（如"每周少点 2 次外卖可省约 X 元"）；
4. 最后提醒：本报告仅基于账单数据，不构成投资或消费承诺。
只依据上面给出的数字回答，不要编造额外数据。用中文。
"""
        client = OpenAI(api_key=key, base_url="https://api.deepseek.com")
        resp = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.4,
        )
        return resp.choices[0].message.content
    except Exception as e:
        st.warning(f"大语言模型调用失败，已回退为纯统计模板报告（{type(e).__name__}）")
        return None


def build_fallback(monthly, cat_month, mom, last, prev, flow: str = "expense") -> str:
    top = cat_month[last].sort_values(ascending=False)
    top2 = "、".join(f"{c} {v:.0f} 元" for c, v in top.head(2).items())
    surge_txt = "暂无环比数据（仅上传了一个月的账单）"
    if prev is not None and len(mom[mom > 0]) > 0:
        s = mom[mom > 0].head(1)
        surge_txt = f"{s.index[0]}环比增加约 {s.iloc[0]:.0f} 元"
    total = monthly.sum()
    if flow == "income":
        lines = [
            f"**一句话总结**：样本期内共收入 {total:.0f} 元，最近月（{last}）收入 {top.sum():.0f} 元。",
            f"**收入最多**：{top2}。",
            f"**环比变化**：{surge_txt}。",
            "**建议**：可结合收入最多的来源与环比变化安排储蓄和必要开支；收入波动较大时，优先预留应急资金。",
            "",
            "*本报告仅基于账单数据的统计解读，不构成投资或消费承诺。*",
        ]
    else:
        lines = [
            f"**一句话总结**：样本期内共支出 {total:.0f} 元，最近月（{last}）支出 {top.sum():.0f} 元。",
            f"**花得最多**：{top2}。",
            f"**环比变化**：{surge_txt}。",
            "**建议**：可先从支出最高的分类入手，查看是否有可削减的非必要项；对环比激增的分类核对是否为一次性支出。",
            "",
            "*本报告仅基于账单数据的统计解读，不构成投资或消费承诺。*",
        ]
    return "\n\n".join(lines)


# ---------------------------------------------------------------- 建模（第三方数据集）
@st.cache_data(show_spinner=False)
def train_baseline() -> float:
    """UCI Default of Credit Card Clients：逻辑回归 5 折交叉验证 AUC（指标七）。"""
    path = DATA_DIR / "uci_credit_card.csv"
    if not path.exists():
        return float("nan")
    df = pd.read_csv(path)
    y = (df["default payment next month"] == 1).astype(int)
    feats = ["LIMIT_BAL", "AGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
             "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "PAY_AMT1", "PAY_AMT2", "PAY_AMT3"]
    X = df[feats].fillna(0)
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])
    scores = cross_val_score(
        model, X, y, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="roc_auc",
    )
    return float(scores.mean())


# ---------------------------------------------------------------- 宏观基准（国家统计局官方数据）
CAT_TO_MACRO = {
    "餐饮外卖": "食品烟酒",
    "交通出行": "交通通信",
    "通讯宽带": "交通通信",
    "医疗健康": "医疗保健",
    "休闲娱乐": "教育文化娱乐",
    "教育学习": "教育文化娱乐",
    "日用品": "生活用品及服务",
    "水电燃气": "居住",
    "购物": "其他用品及服务",
}


@st.cache_data(show_spinner=False)
def load_macro() -> pd.DataFrame:
    path = DATA_DIR / "macro_consumption_2025.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def macro_compare(cat_month, last, scope: str = "全国") -> pd.DataFrame | None:
    """你的最近月开销占比 vs 居民人均消费支出构成（2025，国家统计局）。"""
    macro = load_macro()
    col = f"{scope}占比_%"
    if macro.empty or col not in macro.columns or cat_month[last].sum() <= 0:
        return None
    share = cat_month[last] / cat_month[last].sum() * 100
    user = share.groupby(share.index.map(lambda c: CAT_TO_MACRO.get(c, c))).sum()
    cmp = pd.DataFrame({
        "你的占比（%）": user,
        f"{scope}居民平均（%）": macro.set_index("类别")[col],
    }).fillna(0.0)
    cmp = cmp[(cmp["你的占比（%）"] > 0) | (cmp[f"{scope}居民平均（%）"] > 0)]
    cmp = cmp.sort_values("你的占比（%）", ascending=True)
    cmp.index.name = "类别"
    return cmp.reset_index()


def macro_per_capita(scope: str = "全国") -> float | None:
    """该口径下 2025 年居民人均消费支出（元）。"""
    macro = load_macro()
    col = f"{scope}人均支出_元"
    if macro.empty or col not in macro.columns:
        return None
    return float(macro[col].sum())


def partial_month_hints(df: pd.DataFrame) -> list[str]:
    """识别首尾月是否为不完整自然月，避免用户误读走势与环比。"""
    hints = []
    if len(df) == 0:
        return hints
    first, last = df["交易时间"].min(), df["交易时间"].max()
    if first.day > 1:
        hints.append(f"{first:%Y-%m} 自 {first.day} 日开始")
    if last.day < last.days_in_month:
        hints.append(f"{last:%Y-%m} 截至 {last.day} 日")
    return hints


@st.cache_data(show_spinner=False)
def load_retail():
    path = DATA_DIR / "online_retail_daily.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=["交易日期"])


# ---------------------------------------------------------------- 页面
st.title("🩺 家庭日常开销体检")
st.caption("上传账单 → 自动分类汇总 → 4 张图表 → AI 体检报告。原始文件不落盘，匿名统计可一键清除。")
st.markdown("[🌐 在线演示](https://individual-project-bill-health-8bx2jkyfzw3kzfgr5hoyah.streamlit.app/) · "
            "[📦 项目仓库](https://github.com/xiaoyu0616007/individual-project-bill-health)")

with st.expander("🔐 隐私承诺（请先读这三句）"):
    st.markdown(
        "1. **原始账单文件不保存**：仅在当前会话内存中解析，不写入服务器磁盘；\n"
        "2. **只存三个匿名字段**：日期、分类、金额存入本地 SQLite，商户名与商品名从不写入，点下方按钮随时一键清除；\n"
        "3. **发给 AI 的只有汇总数字**：如“餐饮外卖 1400 元”，可勾选“发送内容预览”查看全部外发内容。"
    )
    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("🗑️ 一键清除本地匿名数据", use_container_width=True):
            clear_db()
            st.success("本地匿名数据已清除。")
    with col2:
        preview_on = st.checkbox("发送内容预览", value=False, help="勾选后展示将发送给大语言模型的统计内容")

with st.expander("📥 不会导出账单？三步搞定（微信 / 支付宝，CSV / Excel / PDF 都能直接传）"):
    st.markdown(
        "**微信**：我 → 服务 → 钱包 → 账单 → 右上角常见问题 → 下载账单 → **用于个人对账** → "
        "选择时间段 → 邮箱接收；解压后得到 CSV 或 Excel，**直接拖进下面上传框即可**。\n\n"
        "**微信（带章的证明）**：同一入口选 **用于证明材料** → 邮箱收到 PDF → **直接上传 PDF**，不用转成 CSV"
        "（PDF 里可能有姓名等身份信息，同样只在内存解析、不落盘）。\n\n"
        "**支付宝**：我的 → 账单 → 右上角 ··· → 开具交易流水证明 → **用于个人对账** → "
        "选择时间段 → 申请；解压后得到 CSV，直接上传。\n\n"
        "**手机端怎么传**：先在微信里把导出的文件发给“文件传输助手”，再在手机浏览器点下面的上传框，"
        "从“最近文件 / 下载”里选中它；电脑端直接把文件拖进上传框即可。\n\n"
        "两个平台都支持导出**全部历史记录**；格式不用手动改：CSV、Excel（.xlsx / .xls）、PDF 都能直接上传。"
        "PDF 如有密码，下方会出现密码框，填好再传即可。"
    )

uploaded = st.file_uploader(
    "上传账单文件（CSV / Excel / PDF 均可，无需转换格式）",
    type=["csv", "xlsx", "xls", "pdf"],
)
pdf_pwd = ""
if uploaded is not None and uploaded.name.lower().endswith(".pdf"):
    pdf_pwd = st.text_input(
        "PDF 密码（如有；没有就留空）", type="password",
        help="微信“用于证明材料”导出的 PDF 有时带密码，按导出时的提示填写即可。",
    )

df = None
source = None
if uploaded is not None:
    try:
        df = parse_bill(uploaded, password=pdf_pwd or None)
        source = uploaded.name
        for _w in df.attrs.get("warnings", []):
            st.warning(_w)
    except Exception as e:
        st.error(f"解析失败：{e}")
else:
    # 默认直接展示样例数据的体检报告，访客打开即看到完整效果
    df = pd.read_csv(DATA_DIR / "sample_bill.csv", parse_dates=["交易时间"])
    df = df[df["收/支"] == "支出"].copy()
    df["月份"] = df["交易时间"].dt.to_period("M").astype(str)
    source = "sample_bill.csv（虚构样例）"

if df is not None and len(df) > 0:
    flow = df.attrs.get("flow", "expense")
    if source and "样例" in source:
        st.info("📦 当前展示的是**虚构样例数据**（201 条）的体检报告。在下方上传你自己的账单"
                "（CSV / Excel / PDF 均可，无需转换格式），图表与报告会即时重算为你的真实结果；原始文件不会被保存。")
    elif flow == "income":
        st.success(f"解析成功：**{len(df)}** 条收入记录，来源 {source}。数据范围 "
                   f"{df['交易时间'].min().date()} 至 {df['交易时间'].max().date()}。"
                   "这份文件不含支出记录，以下按收入统计展示，消费结构对比会自动跳过。")
    else:
        st.success(f"解析成功：**{len(df)}** 条支出记录，来源 {source}。数据范围 "
                   f"{df['交易时间'].min().date()} 至 {df['交易时间'].max().date()}。")
    save_anonymous(df)

    hints = partial_month_hints(df)
    if hints:
        st.warning("首尾月份不完整（" + "；".join(hints) + "），月度走势与环比结果仅供参考。"
                   "导出账单时选择完整自然月，可得到更准确的对比。")

    monthly, cat_month, mom, last, prev = summarize(df)
    figs, surge = make_charts(monthly, cat_month, mom, last, prev, flow)

    # ---- AI 报告卡片 ----
    stats = build_stats(monthly, cat_month, mom, flow)
    if preview_on:
        with st.expander("将发送给大语言模型的全部内容", expanded=True):
            st.code(str(stats), language="python")
    with st.spinner("正在生成体检报告…"):
        report = llm_report(stats, flow) or build_fallback(monthly, cat_month, mom, last, prev, flow)
    st.subheader("📋 AI 收入分析报告" if flow == "income" else "📋 AI 开销体检报告")
    st.info(report)
    if st.session_state.get("ai_used") is None:
        st.session_state.ai_used = report is not None

    # ---- 4 张图 ----
    st.subheader("📊 四张核心图表")
    c1, c2 = st.columns(2)
    for i, fig in enumerate(figs):
        (c1 if i % 2 == 0 else c2).plotly_chart(fig, use_container_width=True)

    # ---- 宏观基准对比 ----
    if flow == "income":
        st.subheader("🧭 居民消费结构对比")
        st.info("当前文件只含收入记录，居民消费支出结构对比与消费建议不适用，已自动跳过。"
                "上传含支出记录的账单即可查看这项对比。")
    else:
        st.subheader("🧭 你的开销结构 vs 居民平均")
        scope = st.radio("对比基准", ["全国", "城镇", "农村"], horizontal=True, key="macro_scope")
        cmp = macro_compare(cat_month, last, scope)
        if cmp is not None and len(cmp) > 0:
            avg_col = f"{scope}居民平均（%）"
            figm = px.bar(
                cmp, y="类别", x=["你的占比（%）", avg_col],
                orientation="h", barmode="group",
                title=f"最近月（{last}）各大类支出占比对比（%）",
            )
            figm.update_layout(legend_title_text="")
            st.plotly_chart(figm, use_container_width=True)
            pc = macro_per_capita(scope)
            pc_txt = f"，{scope}居民人均消费支出约 {pc:,.0f} 元/年" if pc else ""
            st.caption(
                f"基准：国家统计局《2025年居民收入和消费支出情况》（2026 年 1 月 19 日发布，"
                f"基于全国 16 万户住户收支与生活状况调查）{pc_txt}。你的账单分类到八大类的对应为近似映射"
                "（餐饮外卖→食品烟酒、交通出行与通讯宽带→交通通信、水电燃气→居住、日用品→生活用品及服务、"
                "休闲娱乐→教育文化娱乐、医疗健康→医疗保健、购物→其他用品及服务），占比对比仅供参考。"
            )
        else:
            st.caption("暂无宏观数据文件（data/macro_consumption_2025.csv）或账单无有效金额。")

    # ---- 建模基准 ----
    with st.expander("🔬 第三方数据集建模基准（UCI 30,000 条，逻辑回归 5 折交叉验证）"):
        auc = train_baseline()
        if auc == auc:
            st.metric("模型性能 AUC", f"{auc:.3f}", delta="目标 ≥ 0.70",
                      delta_color="normal" if auc >= 0.70 else "inverse")
            st.caption("数据来源：UCI Default of Credit Card Clients（Dua & Graff, 2019）。"
                       "该模型仅用于分析与建模方法验证，不用于你的账单。")
        else:
            st.warning("未找到 data/uci_credit_card.csv")

    # ---- 第二公开数据集基准 ----
    with st.expander("🧪 第二公开数据集基准（UCI Online Retail 电商订单流水）"):
        retail = load_retail()
        if retail is not None and len(retail) > 0:
            st.caption(
                f"数据范围 {retail['交易日期'].min():%Y-%m-%d} 至 {retail['交易日期'].max():%Y-%m-%d}，"
                f"共 {len(retail):,} 组日交易记录。同一套\"日期/分类/金额\"匿名三字段管线，"
                "直接适配另一来源的真实流水数据。"
            )
            retail["月份"] = retail["交易日期"].dt.to_period("M").astype(str)
            m2 = retail.groupby("月份")["金额"].sum()
            st.plotly_chart(px.line(m2.reset_index(), x="月份", y="金额", markers=True,
                                    title="电商流水月度交易额走势（英镑，第三方数据）")
                            .update_xaxes(type="category"),
                            use_container_width=True)
            top2 = retail.groupby("交易分类")["金额"].sum().sort_values(ascending=False)
            st.plotly_chart(px.bar(top2.reset_index(), x="金额", y="交易分类", orientation="h",
                                   title="电商流水商品类别交易额 TOP（关键词近似归类）")
                            .update_yaxes(autorange="reversed"),
                            use_container_width=True)
            st.caption("数据来源：UCI Online Retail（Dua & Graff, 2019），英国电商个人订单流水；"
                       "本表为其按日聚合的精简版，商品类别由商品描述关键词近似归类，仅用于验证解析与聚合管线对不同来源流水的适配性。")
        else:
            st.warning("未找到 data/online_retail_daily.csv")
else:
    if uploaded is not None and df is not None:
        st.warning("没有在文件中识别到支出或收入记录。请确认导出的是完整账单明细（「收/支」列应包含“支出”或“收入”）；"
                   "若 PDF 是扫描件或内容不完整，可改用“用于个人对账”导出的 CSV / Excel。")
    st.markdown(
        "请上传微信或支付宝导出的账单文件（CSV / Excel / PDF 均可，无需转换格式），即可生成你自己的体检报告。\n\n"
        "（若页面没有显示图表，可刷新重试；样例数据已内置，正常情况下打开页面即可看到示例效果。）"
    )

# ---- 页脚：版本标识与数据说明 ----
st.caption(
    "版本：2026-12-18 更新（支持 CSV / Excel / PDF 直接上传 + 商户名消费归类）｜ "
    "上传的账单只解析为“日期 / 分类 / 金额”三字段临时保存，原始文件不保留，页面提供一键清除。"
)
