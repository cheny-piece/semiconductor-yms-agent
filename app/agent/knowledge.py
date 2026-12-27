from __future__ import annotations

from functools import lru_cache
import math
import re
from typing import Any

from app.db.sqlite_store import YmsSqliteStore

DEFAULT_VERIFIED_CASE_POOL_LIMIT = 200
DEFAULT_PITFALL_POOL_LIMIT = 200


YMS_KNOWLEDGE_DOCS: list[dict[str, Any]] = [
    {
        "doc_id": "KB-01",
        "defect_type": "Edge-Ring",
        "title": "Edge-Ring（边缘环状缺陷）工艺机理与排查指南",
        "aliases": ["边缘环", "边缘环缺陷", "射频时长", "聚焦环磨损", "focus ring"],
        "typical_steps": ["ETCH_MAIN", "CVD_OXIDE", "CMP_POLISH"],
        "mechanism": "常见于等离子刻蚀腔室边缘聚焦环（Focus Ring / Edge Ring）RF 累计时长超限磨损，导致晶圆边缘电场畸变、刻蚀速率不均或边缘 CD 漂移；也见于 CVD 边缘气体分布异常或 CMP 边缘过抛。",
        "wat_signature": "接触电阻（contact_res_ohm）与边缘线宽（edge_cd_nm）显著升高。",
        "recommended_actions": [
            "核查嫌疑刻蚀腔室 RF Hours Since PM 是否接近或超过 350~400h 阈值",
            "安排停机检查 Focus Ring 磨损厚度并更换边缘套件",
            "更换后跑 2 片控片（Monitor Wafer）验证边缘 CD 与颗粒度",
        ],
    },
    {
        "doc_id": "KB-02",
        "defect_type": "Center",
        "title": "Center（中心聚集缺陷）工艺机理与排查指南",
        "aliases": ["中心聚集", "中心不良", "中心区域失效", "喷淋头堵塞"],
        "typical_steps": ["CVD_OXIDE", "ETCH_MAIN"],
        "mechanism": "多由 CVD 腔室中心喷淋头（Showerhead）孔洞微堵、中心气体流量计（MFC）零点漂移或温控中心区偏移导致膜厚/应力异常。",
        "wat_signature": "NMOS 阈值电压（vt_nmos_mv）中心偏高，膜厚均匀性（WiW NU%）恶化。",
        "recommended_actions": [
            "检查 CVD 腔室中心/边缘双区气体流量比与 MFC 校准日志",
            "检查喷淋头沉积物剥落与中心 Heater 控温曲线",
            "执行腔室 Dry Clean 后验证中心膜厚与颗粒监控片",
        ],
    },
    {
        "doc_id": "KB-03",
        "defect_type": "Scratch",
        "title": "Scratch（线性/弧形划伤）工艺机理与排查指南",
        "aliases": ["划痕", "微划痕", "线状划痕", "弧形划痕", "机械手划伤"],
        "typical_steps": ["CMP_POLISH", "LITHO_DUV", "ETCH_MAIN"],
        "mechanism": "通常由 CMP 研磨垫（Pad）修整过期、研磨液（Slurry）大颗粒团聚引起弧形微划伤，或机械手（Robot Blade）/晶圆对准器接触异常引起直线划伤。",
        "wat_signature": "划伤路径上金属线断路或桥接，局部 Die 失效呈高长宽比线状分布。",
        "recommended_actions": [
            "立即暂停嫌疑 CMP Platen，检查研磨垫修整盘（Conditioner）与 Slurry 过滤器压差",
            "检查传输机械手真空吸盘与晶圆传输路径是否偏移",
            "抽检同批次前后片确认划伤方向是否一致以区分 CMP 与 Robot 原因",
        ],
    },
    {
        "doc_id": "KB-04",
        "defect_type": "Donut",
        "title": "Donut（甜甜圈中环缺陷）工艺机理与排查指南",
        "aliases": ["甜甜圈", "中环缺陷", "中环离焦", "静电吸盘", "圆环失效"],
        "typical_steps": ["LITHO_DUV", "ETCH_MAIN"],
        "mechanism": "多与光刻机晶圆卡盘（Wafer Chuck）中环真空吸附不均引起局部离焦（Defocus），或刻蚀腔室静电卡盘（ESC）中环背吹氦气冷却异常有关。",
        "wat_signature": "栅氧击穿电压（gate_ox_bdv_v）下降，中环光刻套刻/焦深窗口收窄。",
        "recommended_actions": [
            "检查光刻机 Chuck 真空度与平坦度自检日志（Focus Map）",
            "清洁 Chuck 表面微粒并复测晶圆翘曲度（Bow/Warp）",
            "核查对应 Stage 近期维护与对准漂移记录",
        ],
    },
    {
        "doc_id": "KB-05",
        "defect_type": "Edge-Loc",
        "title": "Edge-Loc（单侧边缘局部缺陷）工艺机理与排查指南",
        "aliases": ["边缘局部", "边沿局部", "单侧边缘失效", "去边偏心"],
        "typical_steps": ["ETCH_MAIN", "LITHO_DUV", "CMP_POLISH"],
        "mechanism": "晶圆单侧边缘局部聚集失效，常见于传输机械手夹持边缘损伤、光刻涂胶边缘去边（EBR）偏心或腔室局部排气口气流扰动。",
        "wat_signature": "单侧边缘 Die 集中失效，其余方位良率正常。",
        "recommended_actions": [
            "确认缺陷方位与晶圆 Notch 角度是否固定一致",
            "检查涂胶机 EBR 喷嘴偏心度与机械手取放片位置",
        ],
    },
    {
        "doc_id": "KB-06",
        "defect_type": "Loc",
        "title": "Loc（非中心局部块状缺陷）工艺机理与排查指南",
        "aliases": ["局部块状", "局部团块", "掩膜污染", "掩模污染", "固定坐标失效"],
        "typical_steps": ["CVD_OXIDE", "LITHO_DUV", "ETCH_MAIN"],
        "mechanism": "常由光罩（Reticle）局部污染、腔室顶部颗粒掉落形成局部死区，或液滴残留导致块状图形缺陷。",
        "wat_signature": "局部连续区域高密度失效，可能呈现周期性或固定坐标重复。",
        "recommended_actions": [
            "跨晶圆叠图检查失效坐标是否固定（判断光罩污染 vs 腔室随机颗粒掉落）",
            "检查对应腔室颗粒监控与光罩表面检测报告",
        ],
    },
    {
        "doc_id": "KB-07",
        "defect_type": "Random",
        "title": "Random（全片随机分布缺陷）工艺机理与排查指南",
        "aliases": ["随机缺陷", "随机散点", "全片散点", "均匀散点"],
        "typical_steps": ["CVD_OXIDE", "ETCH_MAIN", "CMP_POLISH"],
        "mechanism": "全片均匀散点失效，多与洁净室颗粒基线升高、化学品/超纯水过滤失效、或整批材料微缺陷有关。",
        "wat_signature": "各分区坏点密度接近，无明显空间聚集或方位偏好。",
        "recommended_actions": [
            "核查全厂化学品过滤器压差与腔室颗粒基线监控（PWP）",
            "对比同材料批次（Raw Wafer Lot）确认是否来料问题",
        ],
    },
    {
        "doc_id": "KB-08",
        "defect_type": "Near-full",
        "title": "Near-full（整片大面积失效）工艺机理与排查指南",
        "aliases": ["整片失效", "整片不良", "全片失效", "假性失效", "探针卡接触不良"],
        "typical_steps": ["LITHO_DUV", "ETCH_MAIN", "CVD_OXIDE"],
        "mechanism": "整片 65% 以上 Die 失效，通常为重大工艺事故：漏做工序、Recipe 错配、光刻严重套刻偏移或测试程序/探针卡接触故障。",
        "wat_signature": "整片良率暴跌至 35% 以下，需第一时间排查测试机台（CP Probe Card）误测。",
        "recommended_actions": [
            "优先在另一台 CP 测试机复测 1 片，排除探针卡接触不良造成的假性失效",
            "核对 MES 工艺路线与 Recipe 版本是否发生错配或漏步",
        ],
    },
]


_ZH_STOPWORDS: frozenset[str] = frozenset(
    {
        "如何",
        "怎么",
        "怎样",
        "为什么",
        "请问",
        "是否",
        "能否",
        "可以",
        "应该",
        "哪些",
        "什么",
        "排查",
        "处理",
        "解决",
        "导致",
        "出现",
        "发生",
        "引起",
        "造成",
        "常见",
        "主要",
        "进行",
        "检查",
        "核查",
        "建议",
        "问题",
        "原因",
        "机理",
        "指南",
        "晶圆",
        "缺陷",
        "异常",
        "模式",
        "分析",
        "监控",
    }
)


_GENERIC_ID_SUBTOKENS: frozenset[str] = frozenset({"ch"})
_TOOL_ID_RE = re.compile(r"^[a-z]+-\d+[a-z0-9]*$")
_BARE_CHAMBER_RE = re.compile(r"^(?:ch|chamber|stage|platen)[-_]?[a-z0-9]+$")
_PAREN_ANNOTATION_RE = re.compile(r"[(\[（【][^)\]）】]*[)\]）】]")
_GENERIC_STEP_IDS: frozenset[str] = frozenset(
    str(step).strip().lower()
    for doc in YMS_KNOWLEDGE_DOCS
    for step in (doc.get("typical_steps") or [])
    if str(step).strip()
)


_MAX_TOKENIZE_CACHE_TEXT_LEN = 2000
_MAX_DEFECT_PARSE_CACHE_TEXT_LEN = 256


def _tokenize_uncached(text: str, drop_stopwords: bool) -> frozenset[str]:
    low = text.lower()
    tokens: set[str] = set()
    for compound in re.findall(r"[a-z0-9_\-]+", low):
        tokens.add(compound)
        for sub in re.split(r"[_\-]+", compound):
            if len(sub) >= 2 and sub not in _GENERIC_ID_SUBTOKENS and not sub.isdigit():
                tokens.add(sub)
    for seg in re.findall(r"[\u4e00-\u9fff]{2,}", low):
        if not (drop_stopwords and seg in _ZH_STOPWORDS):
            tokens.add(seg)
        # Emit CJK 2-grams and 3-grams so short Chinese domain terms like "聚焦环" match longer sentences
        for i in range(len(seg) - 1):
            g2 = seg[i : i + 2]
            if not (drop_stopwords and g2 in _ZH_STOPWORDS):
                tokens.add(g2)
        for i in range(len(seg) - 2):
            g3 = seg[i : i + 3]
            if not (drop_stopwords and g3 in _ZH_STOPWORDS):
                tokens.add(g3)
    return frozenset(tokens)


@lru_cache(maxsize=512)
def _tokenize_cached(text: str, drop_stopwords: bool) -> frozenset[str]:
    return _tokenize_uncached(text, drop_stopwords)


def _tokenize(text: str, *, drop_stopwords: bool = False) -> frozenset[str]:
    if not text:
        return frozenset()
    if len(text) <= _MAX_TOKENIZE_CACHE_TEXT_LEN:
        return _tokenize_cached(text, bool(drop_stopwords))
    return _tokenize_uncached(text, bool(drop_stopwords))


def _extract_query_terms(text: str) -> list[str]:
    """Extract clean ASCII/CJK phrase segments even from continuous unspaced Chinese sentences."""
    terms: list[str] = []
    seen: set[str] = set()
    for chunk in re.findall(r"[a-z0-9_\-]+|[\u4e00-\u9fff]{2,}", text.lower()):
        if re.fullmatch(r"[\u4e00-\u9fff]+", chunk):
            # For long continuous Chinese sentences, emit 3-grams & 2-grams excluding stopwords
            if len(chunk) <= 6 and chunk not in _ZH_STOPWORDS and chunk not in seen:
                seen.add(chunk)
                terms.append(chunk)
            for n in (3, 2):
                for i in range(len(chunk) - n + 1):
                    sub = chunk[i : i + n]
                    if sub not in _ZH_STOPWORDS and sub not in seen:
                        seen.add(sub)
                        terms.append(sub)
        elif len(chunk) >= 2 and chunk not in seen:
            seen.add(chunk)
            terms.append(chunk)
    return terms


def _doc_corpus(doc: dict[str, Any]) -> str:
    actions = " ".join(doc.get("recommended_actions") or [])
    aliases = " ".join(doc.get("aliases") or [])
    return (
        f"{doc['defect_type']} {doc['title']} {aliases} {doc['mechanism']} "
        f"{doc['wat_signature']} {' '.join(doc['typical_steps'])} {actions}"
    )


_NON_DEFECT_SENTINELS: frozenset[str] = frozenset(
    {"none", "null", "unknown", "n/a", "na", "无", "正常", "无缺陷"}
)


def _build_defect_alias_map() -> dict[str, str]:
    alias_map: dict[str, str] = {}
    for doc in YMS_KNOWLEDGE_DOCS:
        canonical = doc["defect_type"].lower()
        norm_dash = re.sub(r"[\s_]+", "-", canonical)
        alias_map[canonical] = canonical
        alias_map[norm_dash] = canonical
        alias_map[norm_dash.replace("-", " ")] = canonical
        alias_map[norm_dash.replace("-", "_")] = canonical
        alias_map[norm_dash.replace("-", "")] = canonical
        for alias in doc.get("aliases") or []:
            low_alias = str(alias).strip().lower()
            if low_alias:
                alias_map[low_alias] = canonical
                alias_map[re.sub(r"[\s_\-]+", "", low_alias)] = canonical
    return alias_map


_DEFECT_ALIAS_TO_CANONICAL: dict[str, str] = _build_defect_alias_map()


def _normalize_defect_part(part: str) -> str | None:
    cleaned = part.strip().lower()
    if not cleaned or cleaned in _NON_DEFECT_SENTINELS:
        return None
    direct = _DEFECT_ALIAS_TO_CANONICAL.get(cleaned)
    if direct:
        return direct
    dash_norm = re.sub(r"[\s_]+", "-", cleaned)
    if dash_norm in _DEFECT_ALIAS_TO_CANONICAL:
        return _DEFECT_ALIAS_TO_CANONICAL[dash_norm]
    compact = re.sub(r"[\s_\-]+", "", cleaned)
    if compact in _DEFECT_ALIAS_TO_CANONICAL:
        return _DEFECT_ALIAS_TO_CANONICAL[compact]
    return None


def _parse_defect_parts_uncached(text: str) -> frozenset[str]:
    parts: set[str] = set()
    for seg in re.split(r"[+/,，;；、&|]+", text):
        seg_clean = seg.strip()
        if not seg_clean or seg_clean in _NON_DEFECT_SENTINELS:
            continue
        mapped = _normalize_defect_part(seg_clean)
        if mapped:
            parts.add(mapped)
            continue
        # Extract boundary-delimited English defect classes & unambiguous Chinese aliases from
        # parenthetical/annotated or Chinese-conjunction labels (e.g. "Edge-Ring（边缘环）", "边缘环与划痕").
        scanned = _scan_defect_phrases_in_query(seg_clean)
        if scanned:
            for name, _ in scanned:
                parts.add(name)
            continue
        stem = _PAREN_ANNOTATION_RE.sub(" ", seg_clean).strip()
        if stem in _NON_DEFECT_SENTINELS:
            continue
        # Fallback: space-separated multiple defects (e.g. "Edge-Ring Scratch")
        sub_tokens = [tok for tok in re.split(r"\s+", stem or seg_clean) if tok and tok not in _NON_DEFECT_SENTINELS]
        matched_any = False
        for tok in sub_tokens:
            sub_mapped = _normalize_defect_part(tok)
            if sub_mapped:
                parts.add(sub_mapped)
                matched_any = True
        if not matched_any:
            parts.add(seg_clean)
    return frozenset(parts)


@lru_cache(maxsize=256)
def _parse_defect_parts_cached(text: str) -> frozenset[str]:
    return _parse_defect_parts_uncached(text)


def _parse_defect_parts(raw: str) -> frozenset[str]:
    """Parse canonical defect types from English variants, Chinese aliases, and composite labels."""
    text = str(raw or "").strip().lower()
    if not text:
        return frozenset()
    if len(text) <= _MAX_DEFECT_PARSE_CACHE_TEXT_LEN:
        return _parse_defect_parts_cached(text)
    return _parse_defect_parts_uncached(text)


def clear_knowledge_caches() -> None:
    """Clear bounded in-process lexical tokenization and defect-part caches."""
    _tokenize_cached.cache_clear()
    _parse_defect_parts_cached.cache_clear()


def _build_canonical_defect_patterns() -> tuple[tuple[str, re.Pattern[str]], ...]:
    patterns: list[tuple[str, re.Pattern[str]]] = []
    for doc in sorted(YMS_KNOWLEDGE_DOCS, key=lambda d: len(d["defect_type"]), reverse=True):
        canonical = doc["defect_type"].lower()
        if "-" in canonical:
            left, right = canonical.split("-", 1)
            pat_str = rf"(?<![a-z0-9_\-]){re.escape(left)}(?:[\s_\-]?){re.escape(right)}(?![a-z0-9_\-])"
        else:
            pat_str = rf"(?<![a-z0-9_\-]){re.escape(canonical)}(?![a-z0-9_\-])"
        patterns.append((canonical, re.compile(pat_str)))
    return tuple(patterns)


_CANONICAL_DEFECT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = _build_canonical_defect_patterns()

# Unambiguous Chinese defect-name phrases used to infer canonical defect_type from free-text queries
# (distinct from mechanism terms like "射频时长"/"聚焦环磨损" which should remain open cross-pattern queries).
_CHINESE_DEFECT_ALIAS_PHRASES: tuple[tuple[str, str], ...] = tuple(
    sorted(
        (
            ("edge-ring", "边缘环状缺陷"),
            ("edge-ring", "边缘环缺陷"),
            ("edge-ring", "边缘环"),
            ("center", "中心聚集缺陷"),
            ("center", "中心聚集"),
            ("center", "中心不良"),
            ("center", "中心区域失效"),
            ("scratch", "机械手划伤"),
            ("scratch", "弧形划痕"),
            ("scratch", "线状划痕"),
            ("scratch", "微划痕"),
            ("scratch", "划痕"),
            ("scratch", "划伤"),
            ("donut", "甜甜圈中环缺陷"),
            ("donut", "甜甜圈"),
            ("donut", "中环缺陷"),
            ("donut", "圆环失效"),
            ("edge-loc", "单侧边缘局部缺陷"),
            ("edge-loc", "单侧边缘失效"),
            ("edge-loc", "边缘局部"),
            ("edge-loc", "边沿局部"),
            ("loc", "非中心局部块状缺陷"),
            ("loc", "局部块状"),
            ("loc", "局部团块"),
            ("random", "全片随机分布缺陷"),
            ("random", "随机缺陷"),
            ("random", "随机散点"),
            ("random", "全片散点"),
            ("random", "均匀散点"),
            ("near-full", "整片大面积失效"),
            ("near-full", "整片失效"),
            ("near-full", "整片不良"),
            ("near-full", "全片失效"),
        ),
        key=lambda item: len(item[1]),
        reverse=True,
    )
)


def _scan_defect_phrases_in_query(query: str) -> list[tuple[str, str]]:
    """Scan boundary-delimited English defect names and unambiguous Chinese defect aliases in query."""
    low = query.strip().lower()
    if not low:
        return []
    matched_pairs: list[tuple[str, str]] = []
    covered_spans: list[tuple[int, int]] = []
    for name, pat in _CANONICAL_DEFECT_PATTERNS:
        for m in pat.finditer(low):
            start, end = m.span()
            if any(start >= cs and end <= ce for cs, ce in covered_spans):
                continue
            matched_pairs.append((name, m.group(0)))
            covered_spans.append((start, end))
    for name, phrase in _CHINESE_DEFECT_ALIAS_PHRASES:
        start = low.find(phrase)
        while start != -1:
            end = start + len(phrase)
            if not any(start < ce and end > cs for cs, ce in covered_spans):
                matched_pairs.append((name, phrase))
                covered_spans.append((start, end))
            start = low.find(phrase, start + 1)
    return matched_pairs


def _infer_defect_parts_from_query(query: str) -> tuple[set[str], list[str]]:
    """Detect exact boundary-delimited English defect names and unambiguous Chinese defect aliases in query."""
    pairs = _scan_defect_phrases_in_query(query)
    if not pairs:
        return set(), []
    return {name for name, _ in pairs}, [phrase for _, phrase in pairs]


def _resolve_defect_filter(query: str, defect_type: str) -> tuple[frozenset[str], list[str], frozenset[str]]:
    """Compute effective exact defect parts and query-only terms/tokens stripped of defect sub-tokens."""
    defect_parts = _parse_defect_parts(defect_type)
    scanned_pairs = _scan_defect_phrases_in_query(query)
    if not defect_parts:
        defect_parts = frozenset(name for name, _ in scanned_pairs)
        inferred_phrases = [phrase for _, phrase in scanned_pairs]
    else:
        # Also strip Chinese/English alias phrases in query that refer to the SAME explicit defect_type
        # so e.g. query="边缘环", defect_type="Edge-Ring" does not leak "边缘" into Edge-Loc/Center mismatches.
        inferred_phrases = [phrase for name, phrase in scanned_pairs if name in defect_parts]
    defect_source_parts = sorted(defect_parts)
    if defect_type.strip() and defect_parts:
        defect_source_parts.append(defect_type.strip().lower())
    defect_source_parts.extend(inferred_phrases)
    defect_source = " ".join(defect_source_parts)
    defect_tokens = _tokenize(defect_source, drop_stopwords=True) if defect_source else frozenset()
    defect_terms = (set(_extract_query_terms(defect_source)) | defect_tokens) if defect_source else set()
    query_only_terms = [t for t in _extract_query_terms(query) if t not in defect_terms]
    query_only_tokens = (_tokenize(query, drop_stopwords=True) or _tokenize(query, drop_stopwords=False)) - defect_tokens
    return defect_parts, query_only_terms, query_only_tokens


def _filter_mismatch_query_signals(
    query_only_terms: list[str],
    query_only_tokens: set[str] | frozenset[str],
    case_tool: str,
    *,
    strip_generic_steps: bool = False,
) -> tuple[list[str], set[str]]:
    """Prevent cross-tool/cross-chamber/cross-step false positives on defect_mismatch docs/cases.

    When defect_type differs from a KB manual or historical case/pitfall:
    - Bare chamber labels (e.g. CH-A, CH-B, STAGE-1, PLATEN-2) and subtokens derived solely from them
      (e.g. 'stage', 'platen') are not globally unique across tools, so they only count when the
      case's exact tool_id is also mentioned in the query.
    - Tool-family prefixes derived solely from another tool ID in the query (e.g. 'etch' from 'ETCH-02'
      when matching 'ETCH-03' or built-in KB docs) must not cross-match an unrelated tool/manual.
    - Generic process step IDs (e.g. 'ETCH_MAIN') are stripped when targeting another specific tool ID
      or when strip_generic_steps=True (for built-in KB docs that all share generic typical_steps).
    """
    tool_low = case_tool.strip().lower()
    raw_ascii_compounds = {t for t in query_only_terms if re.fullmatch(r"[a-z0-9_\-]+", t)}
    query_tool_ids = {t for t in raw_ascii_compounds if _TOOL_ID_RE.fullmatch(t)}
    tool_matched = bool(tool_low and (tool_low in query_only_tokens or tool_low in raw_ascii_compounds))

    if tool_matched:
        return query_only_terms, set(query_only_tokens)

    # Prefixes that only appeared as part of a specific tool ID (e.g. 'etch' from 'etch-02'),
    # bare chamber IDs and their subtokens (e.g. 'platen' from 'platen-2', 'stage' from 'stage-1'),
    # or generic process step IDs (e.g. 'etch_main') must not cross-match unrelated tools/manuals.
    other_tool_prefixes: set[str] = set()
    bare_chamber_compounds = {c for c in raw_ascii_compounds if _BARE_CHAMBER_RE.fullmatch(c)}
    step_compounds_in_query = (
        {c for c in raw_ascii_compounds if c in _GENERIC_STEP_IDS}
        if (query_tool_ids or strip_generic_steps)
        else set()
    )
    non_tool_compounds = (
        raw_ascii_compounds - query_tool_ids - step_compounds_in_query - bare_chamber_compounds
    )
    non_tool_subtokens: set[str] = set()
    for comp in non_tool_compounds:
        non_tool_subtokens.add(comp)
        for sub in re.split(r"[_\-]+", comp):
            if len(sub) >= 2:
                non_tool_subtokens.add(sub)
    for tid in query_tool_ids:
        prefix = tid.split("-", 1)[0]
        if prefix and prefix not in non_tool_subtokens:
            other_tool_prefixes.add(prefix)

    chamber_only_subtokens: set[str] = set()
    for ch_comp in bare_chamber_compounds:
        chamber_only_subtokens.add(ch_comp)
        for sub in re.split(r"[_\-]+", ch_comp):
            if len(sub) >= 2 and sub not in non_tool_subtokens:
                chamber_only_subtokens.add(sub)

    step_only_subtokens: set[str] = set()
    for step_comp in step_compounds_in_query:
        step_only_subtokens.add(step_comp)
        for sub in re.split(r"[_\-]+", step_comp):
            if len(sub) >= 2 and sub not in non_tool_subtokens:
                step_only_subtokens.add(sub)

    filtered_terms = [
        t
        for t in query_only_terms
        if not _BARE_CHAMBER_RE.fullmatch(t) and t not in step_compounds_in_query
    ]
    filtered_tokens = {
        tok
        for tok in query_only_tokens
        if not _BARE_CHAMBER_RE.fullmatch(tok)
        and tok not in other_tool_prefixes
        and tok not in chamber_only_subtokens
        and tok not in step_only_subtokens
    }
    return filtered_terms, filtered_tokens


def _build_kb_index() -> tuple[dict[str, frozenset[str]], dict[str, str], dict[str, float]]:
    doc_tokens: dict[str, frozenset[str]] = {}
    doc_corpora: dict[str, str] = {}
    df: dict[str, int] = {}
    for doc in YMS_KNOWLEDGE_DOCS:
        corpus = _doc_corpus(doc)
        toks = _tokenize(corpus, drop_stopwords=True)
        doc_tokens[doc["doc_id"]] = toks
        doc_corpora[doc["doc_id"]] = corpus.lower()
        for t in toks:
            df[t] = df.get(t, 0) + 1
    n_docs = len(YMS_KNOWLEDGE_DOCS)
    idf: dict[str, float] = {
        t: math.log((n_docs + 1.0) / (freq + 0.5)) + 0.6 for t, freq in df.items()
    }
    return doc_tokens, doc_corpora, idf


_KB_DOC_TOKENS, _KB_DOC_CORPORA, _KB_TOKEN_IDF = _build_kb_index()


def _weighted_overlap(q_tokens: set[str] | frozenset[str], d_tokens: set[str] | frozenset[str]) -> float:
    score = 0.0
    for tok in q_tokens & d_tokens:
        base_idf = _KB_TOKEN_IDF.get(tok, 1.4)
        # Longer CJK 3-grams and technical ASCII tokens carry higher specificity than 2-grams
        if re.fullmatch(r"[\u4e00-\u9fff]{3,}", tok) or re.fullmatch(r"[a-z0-9_\-]{3,}", tok):
            length_boost = 1.6
        else:
            length_boost = 1.0
        score += base_idf * length_boost
    return score


def search_rejected_pitfalls(
    query: str,
    defect_type: str = "",
    sqlite_store: YmsSqliteStore | None = None,
    top_k: int = 2,
    rejected_bad_cases: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Retrieve negative-feedback pitfall warnings from human-rejected analyses to prevent repeat misdiagnoses."""
    if (sqlite_store is None and rejected_bad_cases is None) or int(top_k) <= 0:
        return []
    defect_parts, query_only_terms, query_only_tokens = _resolve_defect_filter(query, defect_type)
    canonical_hint = " ".join(sorted(defect_parts))
    combined = f"{query} {defect_type} {canonical_hint}".strip()
    if not combined:
        return []

    raw_terms = _extract_query_terms(combined)
    q_tokens = _tokenize(combined, drop_stopwords=True) or _tokenize(combined, drop_stopwords=False)

    bad_case_rows = (
        rejected_bad_cases
        if rejected_bad_cases is not None
        else (sqlite_store.list_rejected_bad_cases(limit=DEFAULT_PITFALL_POOL_LIMIT) if sqlite_store is not None else [])
    )
    scored: list[tuple[float, dict[str, Any]]] = []
    for bc in bad_case_rows:
        pat = str(bc.get("predicted_pattern") or "")
        r_step = str(bc.get("root_step") or "")
        r_tool = str(bc.get("root_tool") or "")
        r_chamber = str(bc.get("root_chamber") or "")
        reason = str(bc.get("rejection_reason") or "未填写原因")
        note = str(bc.get("reviewer_note") or "")
        summary = str(bc.get("executive_summary") or "")

        case_parts = _parse_defect_parts(pat)
        defect_matched = bool(defect_parts and case_parts and (defect_parts & case_parts))
        defect_mismatch = bool(defect_parts and case_parts and not defect_matched)

        if defect_mismatch:
            # Avoid substring/sub-token collision (e.g. 'Loc' matching 'Edge-Loc') and cross-tool bare chamber collision
            eff_terms, eff_tokens = _filter_mismatch_query_signals(query_only_terms, query_only_tokens, r_tool)
            if not eff_tokens and not eff_terms:
                continue
            corpus = f"{r_step} {r_tool} {r_chamber} {reason} {note}"
            corpus_low = corpus.lower()
            c_tokens = _tokenize(corpus, drop_stopwords=True)
            substr_bonus = sum(1.5 for term in eff_terms if term in corpus_low)
            score = _weighted_overlap(eff_tokens, c_tokens) + substr_bonus
        else:
            corpus = f"{pat} {r_step} {r_tool} {r_chamber} {reason} {note} {summary}"
            corpus_low = corpus.lower()
            c_tokens = _tokenize(corpus, drop_stopwords=True)
            substr_bonus = sum(1.5 for term in raw_terms if term in corpus_low)
            score = _weighted_overlap(q_tokens, c_tokens) + substr_bonus
            if defect_matched:
                score += 5.0
        if score <= 0:
            continue

        aid = str(bc.get("analysis_id") or "")
        short_id = aid.removeprefix("YMS-") or aid
        eid = f"PITFALL-{short_id}"
        tool_desc = " / ".join(x for x in (r_step, r_tool, r_chamber) if x)
        note_part = f"（人工批注：{note}）" if note else ""
        mechanism = (
            f"[历史驳回避坑 · {reason}] 历史分析 {aid}（晶圆 {bc.get('wafer_id', '')}）曾将 {pat or '未知模式'} "
            f"{f'归因至 {tool_desc} ' if tool_desc else ''}但被人工驳回{note_part}。"
            f"原误判摘要：{summary[:140]}"
        )
        action_tip = f"避坑核查：历史同类案例曾因「{reason}」被驳回，请核实 WAT/SQL 与 FDC 实测数据后再下结论"
        if note:
            action_tip += f"；参考复核批注：{note}"

        scored.append(
            (
                score,
                {
                    "evidence_id": eid,
                    "source": "rejected_pitfall",
                    "analysis_id": aid,
                    "wafer_id": str(bc.get("wafer_id") or ""),
                    "defect_type": pat,
                    "root_step": r_step,
                    "root_tool": r_tool,
                    "root_chamber": r_chamber,
                    "rejection_reason": reason,
                    "reviewer_note": note,
                    "title": f"驳回避坑提示 {aid}（{pat or '未分类'} · {reason}）",
                    "mechanism": mechanism,
                    "wat_signature": f"避坑警示 · 勿直接复刻原归因: {tool_desc or pat}",
                    "recommended_actions": [action_tip],
                    "score": round(score, 2),
                },
            )
        )

    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[: int(top_k)]]


def search_knowledge_and_cases(
    query: str,
    defect_type: str = "",
    sqlite_store: YmsSqliteStore | None = None,
    top_k: int = 4,
    include_pitfalls: bool = True,
    verified_cases: list[dict[str, Any]] | None = None,
    rejected_bad_cases: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Deterministic IDF-weighted lexical + CJK n-gram + exact defect_type search over YMS KB, verified cases, and rejected pitfalls."""
    defect_parts, query_only_terms, query_only_tokens = _resolve_defect_filter(query, defect_type)
    canonical_hint = " ".join(sorted(defect_parts))
    combined = f"{query} {defect_type} {canonical_hint}".strip()
    raw_terms = _extract_query_terms(combined)
    q_tokens = _tokenize(combined, drop_stopwords=True)
    if not q_tokens:
        q_tokens = _tokenize(combined, drop_stopwords=False)
    results: list[tuple[float, dict[str, Any]]] = []

    kb_mismatch_terms, kb_mismatch_tokens = _filter_mismatch_query_signals(
        query_only_terms,
        query_only_tokens,
        "",
        strip_generic_steps=True,
    )

    for doc in YMS_KNOWLEDGE_DOCS:
        doc_id = doc["doc_id"]
        doc_defect = doc["defect_type"].lower()
        defect_matched = bool(defect_parts and doc_defect in defect_parts)
        defect_mismatch = bool(defect_parts and not defect_matched)
        if defect_mismatch:
            if not kb_mismatch_tokens and not kb_mismatch_terms:
                continue
            corpus_low = _KB_DOC_CORPORA[doc_id]
            d_tokens = _KB_DOC_TOKENS[doc_id]
            overlap_score = _weighted_overlap(kb_mismatch_tokens, d_tokens)
            substr_bonus = sum(1.5 for term in kb_mismatch_terms if term in corpus_low)
            score = overlap_score + substr_bonus
        else:
            corpus_low = _KB_DOC_CORPORA[doc_id]
            d_tokens = _KB_DOC_TOKENS[doc_id]
            overlap_score = _weighted_overlap(q_tokens, d_tokens)
            substr_bonus = sum(1.5 for term in raw_terms if term in corpus_low)
            score = overlap_score + substr_bonus
            if defect_matched:
                score += 6.0
        if score > 0:
            results.append(
                (
                    score,
                    {
                        "evidence_id": doc_id,
                        "source": "yms_process_kb",
                        "defect_type": doc["defect_type"],
                        "title": doc["title"],
                        "mechanism": doc["mechanism"],
                        "wat_signature": doc["wat_signature"],
                        "recommended_actions": doc["recommended_actions"],
                        "score": round(score, 2),
                    },
                )
            )

    if verified_cases is not None or sqlite_store is not None:
        case_rows = (
            verified_cases
            if verified_cases is not None
            else (
                sqlite_store.list_verified_cases(limit=DEFAULT_VERIFIED_CASE_POOL_LIMIT, status="active")
                if sqlite_store is not None
                else []
            )
        )
        for case in case_rows:
            case_parts = _parse_defect_parts(str(case["defect_pattern"]))
            defect_matched = bool(defect_parts and case_parts and (defect_parts & case_parts))
            defect_mismatch = bool(defect_parts and case_parts and not defect_matched)
            if defect_mismatch:
                eff_terms, eff_tokens = _filter_mismatch_query_signals(
                    query_only_terms, query_only_tokens, str(case.get("root_tool") or "")
                )
                if not eff_tokens and not eff_terms:
                    continue
                corpus = (
                    f"{case['root_step']} {case['root_tool']} "
                    f"{case['root_chamber']} {case['summary']} {case['corrective_action']}"
                )
                corpus_low = corpus.lower()
                c_tokens = _tokenize(corpus, drop_stopwords=True)
                substr_bonus = sum(1.5 for term in eff_terms if term in corpus_low)
                score = _weighted_overlap(eff_tokens, c_tokens) + substr_bonus
            else:
                corpus = (
                    f"{case['defect_pattern']} {case['root_step']} {case['root_tool']} "
                    f"{case['root_chamber']} {case['summary']} {case['corrective_action']}"
                )
                corpus_low = corpus.lower()
                c_tokens = _tokenize(corpus, drop_stopwords=True)
                substr_bonus = sum(1.5 for term in raw_terms if term in corpus_low)
                score = _weighted_overlap(q_tokens, c_tokens) + substr_bonus
                if defect_matched:
                    score += 5.0
            if score > 0:
                hit_boost = min(max(int(case.get("hit_count") or 1) - 1, 0), 3) * 0.4
                total_score = score + 0.5 + hit_boost
                results.append(
                    (
                        total_score,
                        {
                            "evidence_id": case["case_id"],
                            "source": "verified_case_memory",
                            "defect_type": case["defect_pattern"],
                            "root_step": case["root_step"],
                            "root_tool": case["root_tool"],
                            "root_chamber": case["root_chamber"],
                            "title": f"已确认历史案例 {case['case_id']} ({case['root_tool']} {case['root_chamber']})",
                            "mechanism": case["summary"],
                            "wat_signature": f"根因机台: {case['root_step']} / {case['root_tool']} / {case['root_chamber']}",
                            "recommended_actions": [case["corrective_action"]],
                            "hit_count": int(case.get("hit_count") or 1),
                            "score": round(total_score, 2),
                        },
                    )
                )

    results.sort(key=lambda x: x[0], reverse=True)
    positive_hits = [item for _, item in results[:top_k]]
    if include_pitfalls and (rejected_bad_cases is not None or sqlite_store is not None):
        pitfalls = search_rejected_pitfalls(
            query=query,
            defect_type=defect_type,
            sqlite_store=sqlite_store,
            top_k=min(2, max(1, int(top_k))),
            rejected_bad_cases=rejected_bad_cases,
        )
        return positive_hits + pitfalls
    return positive_hits


def compact_documents_for_llm(
    docs: list[Any],
    *,
    max_positive: int = 3,
    max_pitfalls: int = 2,
    max_mechanism_chars: int = 200,
) -> list[dict[str, Any]]:
    """Condense KB/case documents while ensuring rejected_pitfall warnings are never evicted by positive hits."""
    pos_docs: list[dict[str, Any]] = []
    pitfall_docs: list[dict[str, Any]] = []
    for d in docs:
        if not isinstance(d, dict):
            continue
        if d.get("source") == "rejected_pitfall":
            if len(pitfall_docs) < max_pitfalls:
                pitfall_docs.append(d)
        elif len(pos_docs) < max_positive:
            pos_docs.append(d)

    out: list[dict[str, Any]] = []
    for d in pos_docs + pitfall_docs:
        entry: dict[str, Any] = {
            "evidence_id": d.get("evidence_id"),
            "defect_type": d.get("defect_type"),
            "title": d.get("title"),
            "mechanism": str(d.get("mechanism") or "")[:max_mechanism_chars],
            "wat_signature": d.get("wat_signature"),
            "recommended_actions": (d.get("recommended_actions") or [])[:2],
        }
        if d.get("source"):
            entry["source"] = d.get("source")
        for key in ("root_step", "root_tool", "root_chamber", "rejection_reason"):
            if d.get(key):
                entry[key] = d.get(key)
        out.append(entry)
    return out
