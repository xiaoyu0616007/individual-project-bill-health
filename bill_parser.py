# -*- coding: utf-8 -*-
"""
账单解析模块：微信 / 支付宝官方导出的 CSV、Excel（.xlsx/.xls）、PDF（或同结构样例数据）
→ 标准 DataFrame（交易时间 / 交易分类 / 商品 / 支付方式 / 金额 / 月份）。

app.py 与 scripts/anonymize.py 共用本模块，保证线上应用与本地脱敏脚本走同一套解析逻辑。
无需用户手动把 Excel / PDF 另存或转成 CSV：按扩展名自动选用解析器。
"""
import io
import re
import unicodedata
from pathlib import Path

import pandas as pd

from categorizer import classify


_RADICAL_FIX = str.maketrans({
    "⺠": "民", "⻢": "马", "⻋": "车", "⻅": "见", "⻉": "贝", "⻔": "门", "⻓": "长", "⻚": "页",
    "⻛": "风", "⻜": "飞", "⻥": "鱼", "⻦": "鸟", "⻧": "卤", "⻨": "麦", "⻩": "黄", "⻪": "黾",
    "⻬": "齐", "⻮": "齿", "⻰": "龙", "⻱": "龟", "⻲": "龟", "⻈": "讠", "⻐": "钅", "⻙": "韦",
    "⻝": "食", "⻠": "饣", "⻣": "骨", "⻤": "鬼", "⺮": "竹", "⺯": "纟", "⺰": "纟", "⺼": "月",
    "⺶": "羊", "⻁": "虎", "⻄": "西", "⻆": "角", "⻊": "足", "⻗": "雨", "⻘": "青", "⺘": "扌",
    "⺙": "攵", "⺭": "礻", "⺬": "礻", "⻂": "衤",
})


def _nfkc(s) -> str:
    """Unicode NFKC 归一化：PDF 字体子集常把“支/金/行/方”等字映射成康熙部首（⽀/⾦/⾏/⽅），
    NFKC 会还原成正常汉字；CJK 部首补充区（如 ⻢/⺠）无兼容分解，用 _RADICAL_FIX 兜底。
    同时把全角括号/数字/斜杠统一成半角。空值统一为空串。"""
    if s is None:
        return ""
    try:
        if pd.isna(s):
            return ""
    except (TypeError, ValueError):
        pass
    return unicodedata.normalize("NFKC", str(s)).translate(_RADICAL_FIX)

_TIME_COLS = ("交易时间", "支付时间", "付款时间", "交易创建时间", "交易日期", "日期", "时间")
_AMOUNT_COLS = ("金额", "金额(元)", "金额（元）", "交易金额")
_DIR_COLS = ("收/支", "收支", "资金流向", "收/付款", "收/支/其他", "收支类型")
_CAT_COLS = ("交易分类", "分类", "交易类型", "类型")
_MERCHANT_COLS = ("交易对方", "商户名称", "对方", "商户")
_ITEM_COLS = ("商品", "商品名称", "商品说明", "商品/商户")
_PAY_COLS = ("支付方式", "收/付款方式", "付款方式", "交易方式")


def _find_header_row(lines, max_scan=30):
    """微信/支付宝导出的 CSV 前几行是说明文字，扫描出真正表头所在行。"""
    keys = ("交易时间", "支付时间", "日期", "时间")
    for i, line in enumerate(lines[:max_scan]):
        if any(k in line for k in keys) and "金额" in line:
            return i
    return 0


def _decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8-sig", errors="replace")


def parse_bill_bytes(raw: bytes, filename: str = "", password: str | None = None) -> pd.DataFrame:
    """按扩展名分派：.xlsx/.xls/.xlsm → Excel，.pdf → PDF，其余按 CSV/文本处理。"""
    suffix = Path(filename or "").suffix.lower()
    if suffix in (".xlsx", ".xls", ".xlsm"):
        return parse_bill_excel(raw)
    if suffix == ".pdf":
        return parse_bill_pdf(raw, password=password)
    return parse_bill_text(_decode(raw))


# ---------------------------------------------------------------- CSV / 文本
def parse_bill_text(text: str) -> pd.DataFrame:
    lines = text.splitlines()
    header_idx = _find_header_row(lines)
    try:
        df = pd.read_csv(io.StringIO("\n".join(lines[header_idx:])))
    except Exception as e:
        raise ValueError(
            f"这个 CSV 文件读不出来（{type(e).__name__}）。请确认是官方导出的账单文件；"
            "如果是 Excel 或 PDF，直接按原格式上传即可，不用转成 CSV。"
        ) from e
    return _normalize(df)


# ---------------------------------------------------------------- Excel
def parse_bill_excel(raw: bytes) -> pd.DataFrame:
    """直接读微信/支付宝导出的 .xlsx/.xls：自动跳过表头前的说明行。"""
    bio = io.BytesIO(raw)
    try:
        table = pd.read_excel(bio, header=None, dtype=str)
    except Exception as e:
        raise ValueError(
            f"这个 Excel 文件读不出来（{type(e).__name__}）。请确认是官方导出的账单文件，"
            "或把它另存为 .xlsx 后再上传。"
        ) from e
    if table.empty:
        raise ValueError("Excel 文件里没有内容。")

    header_idx = 0
    for i in range(min(30, len(table))):
        joined = "".join("" if pd.isna(x) else str(x) for x in table.iloc[i].tolist())
        if any(k in joined for k in ("交易时间", "支付时间", "交易日期", "日期")) and "金额" in joined:
            header_idx = i
            break

    header = [("" if pd.isna(x) else str(x)).strip() for x in table.iloc[header_idx].tolist()]
    df = table.iloc[header_idx + 1:].copy()
    df.columns = header
    # 去掉空表头列与全空行
    df = df.loc[:, [bool(c) for c in df.columns]]
    df = df.dropna(how="all")
    if df.empty:
        raise ValueError("Excel 里没有找到账单记录行。")
    return _normalize(df)


# ---------------------------------------------------------------- PDF
def _pdf_rows_from_tables(pdf) -> tuple[list[list[str]], list[str] | None]:
    """优先用表格结构抽取（官方 PDF 通常是带框线的表格）。"""
    rows, header = [], None
    for page in pdf.pages:
        for table in page.extract_tables() or []:
            for r in table:
                # 单元格内常有换行（如“2026-12-13\n15:14:23”）：换成空格，否则日期与时间会粘在一起无法解析
                cells = [re.sub(r"\s+", " ", _nfkc(c).replace("\n", " ")).strip() for c in r]
                if not any(cells):
                    continue
                joined = "".join(cells)
                if ("交易时间" in joined or "交易日期" in joined or "支付时间" in joined) and "金额" in joined:
                    header = cells  # 表头（跨页重复出现时也覆盖为同一套列名）
                    continue
                if header is not None:
                    rows.append(cells)
    return rows, header


def _page_lines(page) -> list[list[dict]]:
    """把一页 PDF 的单词按纵向坐标聚成行（每行内按 x 从左到右排序）。"""
    words = [
        {**w, "text": _nfkc(w["text"])}
        for w in (page.extract_words(keep_blank_chars=False, use_text_flow=False) or [])
    ]
    groups = []
    for w in words:
        for g in reversed(groups[-6:]):
            if abs(g["top"] - w["top"]) <= 3:
                g["words"].append(w)
                break
        else:
            groups.append({"top": w["top"], "words": [w]})
    groups.sort(key=lambda g: g["top"])
    return [sorted(g["words"], key=lambda w: w["x0"]) for g in groups]


def _header_columns(ws: list[dict]) -> list[dict]:
    """把表头单词按水平间距合并成列（如“金额”+“(元)”）。"""
    cols = []
    for w in ws:
        if cols and w["x0"] - cols[-1]["x1"] < 10:
            cols[-1]["text"] += w["text"]
            cols[-1]["x1"] = max(cols[-1]["x1"], w["x1"])
        else:
            cols.append({"text": w["text"], "x0": w["x0"], "x1": w["x1"]})
    return cols


def _is_pdf_header(ws: list[dict]) -> bool:
    joined = "".join(w["text"] for w in ws)
    return ("交易时间" in joined or "交易日期" in joined or "支付时间" in joined) and "金额" in joined


def _pdf_rows_from_words(pdf) -> tuple[list[list[str]], list[str] | None]:
    """兜底：无框线 PDF 按单词坐标聚成行；逐页用本页表头确定列位置（各页列宽可能不同），
    没有重复表头的页沿用最近一次表头。"""
    header: list[str] | None = None
    centers: list[float] | None = None
    rows: list[list[str]] = []
    for page in pdf.pages:
        lines = _page_lines(page)
        start = 0
        for i, ws in enumerate(lines):
            if _is_pdf_header(ws):
                cols = _header_columns(ws)
                if len(cols) >= 2:
                    header = [c["text"] for c in cols]
                    centers = [(c["x0"] + c["x1"]) / 2 for c in cols]
                    start = i + 1  # 表头之后才是数据行
                break
        if not header or not centers:
            continue  # 还没遇到表头（如封面页）
        for ws in lines[start:]:
            joined = "".join(w["text"] for w in ws)
            if not any(ch.isdigit() for ch in joined):
                continue  # 跳过页标题 / 说明行
            if _is_pdf_header(ws):
                continue  # 本页中间的重复表头
            cells = [""] * len(centers)
            for w in ws:
                xc = (w["x0"] + w["x1"]) / 2
                idx = min(range(len(centers)), key=lambda i: abs(centers[i] - xc))
                cells[idx] = (cells[idx] + " " + w["text"]).strip()
            if any(cells):
                rows.append(cells)
    return rows, header


def parse_bill_pdf(raw: bytes, password: str | None = None) -> pd.DataFrame:
    """直接读官方导出的 PDF 账单（含带表格的证明材料 PDF）。"""
    try:
        import pdfplumber
    except ImportError as e:  # pragma: no cover
        raise ValueError("当前环境缺少 PDF 解析组件（pdfplumber），请改用 CSV / Excel 上传。") from e

    try:
        pdf = pdfplumber.open(io.BytesIO(raw), password=password or "")
    except Exception as e:
        name = type(e).__name__
        # pdfminer 对加密 PDF 抛 PdfminerException(PDFPasswordIncorrect())，异常类型名里不含 Password，需看 repr
        if "Password" in repr(e) or "password" in str(e).lower():
            raise ValueError(
                "这份 PDF 有密码保护：请在下方“PDF 密码（如有）”里填写密码后重试；"
                "或改用微信“用于个人对账”导出的 CSV / Excel（不需要密码）。"
            ) from e
        raise ValueError(
            f"这个 PDF 打不开（{name}）。请确认是官方导出的账单 PDF；如果是加密文件，请先解除密码。"
        ) from e

    try:
        rows, header = _pdf_rows_from_tables(pdf)
        if not rows or header is None or "金额" not in "".join(header):
            w_rows, w_header = _pdf_rows_from_words(pdf)
            if w_rows:
                rows, header = w_rows, w_header
    finally:
        pdf.close()

    if not rows or not header:
        raise ValueError(
            "没在这个 PDF 里找到账单表格。请确认是微信“交易明细证明 / 用于证明材料”或支付宝导出的账单 PDF；"
            "也可以直接用“用于个人对账”导出的 CSV / Excel。"
        )

    ncol = max(len(header), max(len(r) for r in rows))
    header = list(header) + [f"列{i}" for i in range(len(header), ncol)]
    fixed = []
    for r in rows:
        r = list(r) + [""] * (ncol - len(r))
        fixed.append(r)
    df = pd.DataFrame(fixed, columns=header[:ncol])
    df = df.dropna(how="all")
    return _normalize(df)


# ---------------------------------------------------------------- 统一字段映射
def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """把不同来源的表统一成：交易时间 / 金额 / 交易分类 / 商品 / 支付方式 / 月份。"""
    colmap: dict[str, str] = {}
    for c in df.columns:
        cs = _nfkc(c).strip().replace(" ", "")
        if cs in _TIME_COLS:
            colmap.setdefault("交易时间", c)
        elif cs in _AMOUNT_COLS:
            colmap.setdefault("金额", c)
        elif cs in _DIR_COLS:
            colmap.setdefault("收/支", c)
        elif cs in _CAT_COLS:
            colmap.setdefault("交易分类", c)
        elif cs in _MERCHANT_COLS:
            colmap.setdefault("商户", c)
        elif cs in _ITEM_COLS:
            colmap.setdefault("商品", c)
        elif cs in _PAY_COLS:
            colmap.setdefault("支付方式", c)

    missing = [k for k in ("交易时间", "金额") if k not in colmap]
    if missing:
        raise ValueError(
            f"未识别到必需字段：{'、'.join(missing)}。"
            "请确认是微信/支付宝官方导出的账单（CSV、Excel 或 PDF 都可以直接上传，不用转换格式）。"
        )

    warnings: list[str] = []
    flow = "expense"
    out = pd.DataFrame(index=df.index)
    out["交易时间"] = pd.to_datetime(df[colmap["交易时间"]].map(_nfkc), errors="coerce")
    out["金额"] = pd.to_numeric(
        df[colmap["金额"]].map(_nfkc).str.replace(r"[¥￥,\s元]", "", regex=True).replace({"nan": ""}),
        errors="coerce",
    )

    merchant = df[colmap["商户"]].map(_nfkc) if "商户" in colmap else pd.Series("", index=df.index)
    item = df[colmap["商品"]].map(_nfkc) if "商品" in colmap else pd.Series("", index=df.index)
    out["商户名"] = (merchant.str.strip() + " " + item.str.strip()).str.strip()
    out["支付方式"] = df[colmap["支付方式"]].map(_nfkc) if "支付方式" in colmap else ""

    if "收/支" in colmap:
        direction = df[colmap["收/支"]].map(_nfkc).str.replace(r"\s+", "", regex=True)
        neutral = direction.str.contains("不计", na=False)
        is_expense = direction.str.contains("支", na=False) & ~neutral
        is_income = direction.str.contains("收入|转入|退款", na=False) & ~neutral & ~is_expense
        if is_expense.any():
            # 同时含支出与收入时优先保留支出（与原行为一致）
            out = out[is_expense]
            flow = "expense"
        elif is_income.any():
            # 官方导出可能只含收入：保留收入记录，不能让上传失败
            out = out[is_income]
            flow = "income"
            warnings.append("文件里只有收入记录，已自动按收入统计展示。")
        else:
            keep = ~neutral
            if not keep.any():
                keep = pd.Series(False, index=df.index)
            out = out[keep]
            warnings.append("「收/支」列里没有识别到“支出”或“收入”标记，已保留其余记录按支出统计。")
    else:
        warnings.append("文件里没有“收/支”列，已把全部记录按支出统计；若含收入会略有偏差。")

    if "交易分类" in colmap:
        cat_raw = pd.Series(df.loc[out.index, colmap["交易分类"]].map(_nfkc), index=out.index)
    else:
        cat_raw = pd.Series("", index=out.index)

    out = out.dropna(subset=["交易时间", "金额"])
    out["金额"] = out["金额"].abs()

    # 消费分类：平台已有分类则沿用，否则按商户名关键词归类（微信账单属于后者）
    if "交易分类" in colmap:
        raw_cat = cat_raw.reindex(out.index).fillna("")
    else:
        raw_cat = pd.Series("", index=out.index)
    out["交易分类"] = [classify(m, c, c) for m, c in zip(out["商户名"], raw_cat)]
    out["商品"] = out["商户名"]

    out["月份"] = out["交易时间"].dt.to_period("M").astype(str)
    out = out.reset_index(drop=True)
    out.attrs["warnings"] = warnings
    out.attrs["flow"] = flow
    return out


def parse_bill(uploaded, password: str | None = None) -> pd.DataFrame:
    """Streamlit UploadedFile（或任何带 getvalue()/name 的对象）。"""
    return parse_bill_bytes(uploaded.getvalue(), getattr(uploaded, "name", ""), password=password)
