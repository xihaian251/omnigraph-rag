"""Bundled demo corpus: a miniature research report plus its seeded topology.

Used by the offline examples (``examples/``), the reproducible benchmark and
the test-suite fixtures. The seeded entities/relations stand in for LLM
extraction so demos run with zero network access.
"""

from __future__ import annotations

from omnigraph_rag.core.schemas import EntityType

FABLE_REPORT_PAGES: list[str] = [
    "\n".join(
        [
            "华辰智驾（武汉）科技有限公司 2026 年度投资价值分析报告",
            "",
            "摘要",
            "华辰智驾是国内领先的智能驾驶Tier-1供应商，本报告从业务结构、财务表现、"
            "竞争格局与风险四个维度评估其投资价值。核心结论：L4干线物流方案已进入商业化元年，"
            "公司卡位车规级域控制器，2027年营收有望突破80亿元。",
            "",
            "1 业务概览",
            "公司成立于2016年，总部位于武汉光谷。主营业务包括车规级智能驾驶域控制器、"
            "高精地图融合定位模块以及面向干线物流的L4自动驾驶解决方案。",
            "1.1 产品矩阵",
            "域控制器产品线覆盖单SoC轻量版与四SoC旗舰版，支持英伟达Orin与地平线征程6双平台，"
            "已定点车型合计37款，生命周期预估订单金额超过120亿元。",
            "1.2 客户结构",
            "前五大客户收入占比58%，其中头部新能源车企贡献34%。客户集中度较高，"
            "但头部客户订单具备三年以上锁定量价，风险总体可控。",
        ]
    ),
    "\n".join(
        [
            "2 财务分析",
            "2025年公司实现营业收入41.2亿元，同比增长67%；毛利率21.4%，较上年提升3.1个百分点；"
            "归母净利润3.8亿元，首次实现全年盈利。经营性现金流净额4.6亿元，回款质量良好。",
            "研发投入9.3亿元，占营收22.6%，主要投向大模型端到端感知与车规功能安全认证。",
            "",
            "3 竞争格局",
            "国内智能驾驶Tier-1市场CR5为62%，华辰智驾以11%的份额排名第三，"
            "落后于德赛西威与经纬恒润。在L4干线物流细分市场，公司份额达到35%，位居第一。",
            "公司核心壁垒在于车规级域控的量产一致性经验与550人规模的算法团队。",
            "",
            "4 风险提示",
            "汽车行业价格战可能导致域控制器单价年均下降8%以上；大客户集中度偏高；"
            "L4法规落地节奏存在不确定性。投资者需密切关注2026年Q3的新定点情况。",
        ]
    ),
]

FABLE_DOCUMENT_ID = "fable-2026"

SEEDED_ENTITIES: dict[str, tuple[EntityType, str]] = {
    "华辰智驾": (EntityType.COMPANY, "智能驾驶Tier-1供应商"),
    "英伟达Orin": (EntityType.PRODUCT, "车规级SoC平台"),
    "地平线征程6": (EntityType.PRODUCT, "国产车规级SoC平台"),
    "域控制器": (EntityType.PRODUCT, "车规级智能驾驶域控制器"),
    "L4自动驾驶": (EntityType.TECHNOLOGY, "高级别自动驾驶技术方案"),
    "干线物流": (EntityType.INDUSTRY, "L4商业化落地场景"),
    "武汉光谷": (EntityType.LOCATION, "公司总部所在地"),
    "德赛西威": (EntityType.COMPANY, "国内智能驾驶Tier-1龙头"),
    "经纬恒润": (EntityType.COMPANY, "国内智能驾驶Tier-1厂商"),
    "毛利率": (EntityType.METRIC, "盈利能力核心指标"),
    "营业收入": (EntityType.METRIC, "公司规模指标"),
    "研发投入": (EntityType.METRIC, "技术创新投入指标"),
}

SEEDED_RELATIONS: list[tuple[str, str, str, str]] = [
    ("华辰智驾", "武汉光谷", "headquartered_in", "总部位于武汉光谷"),
    ("华辰智驾", "英伟达Orin", "adopts_platform", "域控制器支持英伟达Orin平台"),
    ("华辰智驾", "地平线征程6", "adopts_platform", "域控制器支持地平线征程6平台"),
    ("华辰智驾", "域控制器", "supplies_product", "主营车规级智能驾驶域控制器"),
    ("域控制器", "L4自动驾驶", "enables_technology", "域控制器支撑L4自动驾驶方案"),
    ("华辰智驾", "干线物流", "operates_in", "L4方案落地干线物流场景"),
    ("华辰智驾", "德赛西威", "competes_with", "智能驾驶Tier-1市场竞争"),
    ("华辰智驾", "经纬恒润", "competes_with", "智能驾驶Tier-1市场竞争"),
    ("华辰智驾", "毛利率", "reports_metric", "披露毛利率指标"),
    ("华辰智驾", "营业收入", "reports_metric", "披露营业收入指标"),
    ("华辰智驾", "研发投入", "reports_metric", "披露研发投入指标"),
]
