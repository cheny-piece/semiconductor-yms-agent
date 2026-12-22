from __future__ import annotations

import re
from typing import Any

from app.db.sqlite_store import YmsSqliteStore


YMS_KNOWLEDGE_DOCS: list[dict[str, Any]] = [
    {
        "doc_id": "KB-01",
        "defect_type": "Edge-Ring",
        "title": "Edge-Ring（边缘环状缺陷）工艺机理与排查指南",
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
        "typical_steps": ["LITHO_DUV", "ETCH_MAIN", "CVD_OXIDE"],
        "mechanism": "整片 65% 以上 Die 失效，通常为重大工艺事故：漏做工序、Recipe 错配、光刻严重套刻偏移或测试程序/探针卡接触故障。",
        "wat_signature": "整片良率暴跌至 35% 以下，需第一时间排查测试机台（CP Probe Card）误测。",
        "recommended_actions": [
            "优先在另一台 CP 测试机复测 1 片，排除探针卡接触不良造成的假性失效",
            "核对 MES 工艺路线与 Recipe 版本是否发生错配或漏步",
        ],
    },
]


def _tokenize(text: str) -> set[str]:
    low = text.lower()
    tokens: set[str] = set(re.findall(r"[a-z0-9_\-]+", low))
    for seg in re.findall(r"[\u4e00-\u9fff]{2,}", low):
        tokens.add(seg)
        # Emit CJK 2-grams and 3-grams so short Chinese domain terms like "聚焦环" match longer sentences
        for i in range(len(seg) - 1):
            tokens.add(seg[i : i + 2])
        for i in range(len(seg) - 2):
            tokens.add(seg[i : i + 3])
    return tokens


def search_knowledge_and_cases(
    query: str,
    defect_type: str = "",
    sqlite_store: YmsSqliteStore | None = None,
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Deterministic lexical + CJK n-gram + defect_type-boosted search over YMS KB and human-verified cases."""
    raw_terms = [t for t in re.split(r"[\s,，。;；/]+", f"{query} {defect_type}".strip().lower()) if len(t) >= 2]
    q_tokens = _tokenize(f"{query} {defect_type}")
    defect_low = defect_type.strip().lower()
    results: list[tuple[float, dict[str, Any]]] = []

    for doc in YMS_KNOWLEDGE_DOCS:
        corpus = f"{doc['defect_type']} {doc['title']} {doc['mechanism']} {doc['wat_signature']} {' '.join(doc['typical_steps'])}"
        corpus_low = corpus.lower()
        d_tokens = _tokenize(corpus)
        overlap = len(q_tokens & d_tokens)
        substr_bonus = sum(3.0 for term in raw_terms if term in corpus_low)
        score = float(overlap) + substr_bonus
        if defect_low and doc["defect_type"].lower() in defect_low:
            score += 6.0
        if score > 0:
            results.append(
                (
                    score,
                    {
                        "evidence_id": doc["doc_id"],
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

    if sqlite_store is not None:
        for case in sqlite_store.list_verified_cases(limit=30, status="active"):
            corpus = f"{case['defect_pattern']} {case['root_step']} {case['root_tool']} {case['root_chamber']} {case['summary']} {case['corrective_action']}"
            corpus_low = corpus.lower()
            c_tokens = _tokenize(corpus)
            substr_bonus = sum(3.0 for term in raw_terms if term in corpus_low)
            score = float(len(q_tokens & c_tokens)) + substr_bonus
            if defect_low and case["defect_pattern"].lower() in defect_low:
                score += 5.0
            if score > 0:
                hit_boost = min(max(int(case.get("hit_count") or 1) - 1, 0), 3) * 0.4
                results.append(
                    (
                        score + 0.5 + hit_boost,
                        {
                            "evidence_id": case["case_id"],
                            "source": "verified_case_memory",
                            "defect_type": case["defect_pattern"],
                            "title": f"已确认历史案例 {case['case_id']} ({case['root_tool']} {case['root_chamber']})",
                            "mechanism": case["summary"],
                            "wat_signature": f"根因机台: {case['root_step']} / {case['root_tool']} / {case['root_chamber']}",
                            "recommended_actions": [case["corrective_action"]],
                            "hit_count": int(case.get("hit_count") or 1),
                            "score": round(score + 0.5 + hit_boost, 2),
                        },
                    )
                )

    results.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in results[:top_k]]
