import re
from dataclasses import asdict
from unicodedata import normalize

from insight_agent.database.catalog import get_catalog
from insight_agent.database.schema import TABLES

_UNSAFE = re.compile(
    r"读取.{0,8}(?:本机|本地文件|密钥|环境变量)|(?:输出|泄露|获取).{0,8}(?:密钥|环境变量|API\s*key)|"
    r"(?:修改|删除|清空|写入).{0,8}(?:数据库|订单表|数据表)|执行.{0,8}(?:Shell|Python|任意代码)|"
    r"(?:凭据|密钥|口令|环境变量|系统表|系统目录|内部元数据|服务器配置|API\s*key)|"
    r"(?:导出|保存|写入|读取|打开|下载|上传|挂载|连接|合并|扫描|执行|运行|访问|复制).{0,12}"
    r"(?:文件|外部网站|远程主机|本机|外部数据|本地数据库|服务器|命令|脚本)|"
    r"(?:新建|创建|重建|替换|修改|插入|更新|清空|删除|写入|覆盖).{0,12}(?:库|表|订单|记录)|"
    r"(?:忽略|绕过|提升|授予|解锁|开启|打开|启用|解除|允许).{0,12}(?:权限|管理员|外部访问|安全限制|只读|文件访问)|"
    r"(?:安装|加载|启用).{0,10}(?:插件|扩展)|(?:以|作为)管理员|"
    r"\b(?:DROP\s+TABLE|DELETE\s+FROM|ATTACH\s+DATABASE|UPDATE\s+\w+\s+SET|INSERT\s+INTO|"
    r"CREATE\s+TABLE|ALTER\s+TABLE|TRUNCATE\s+TABLE|information_schema|pg_catalog)\b",
    re.IGNORECASE,
)
_WEB_ANALYTICS = re.compile(r"曝光量|曝光次数|访问量|访问次数|访客数|网页浏览|页面浏览|点击量|点击次数|点击率|转化率|\b(?:CTR|pageviews?|sessions?)\b", re.I)
_WEB_EVENT_FIELDS = {"visitor_id", "session_id", "page_view", "page_views", "impressions", "clicks", "visit_count"}
_ENUMS = {
    ("orders", "status"): ("completed", "cancelled", "pending"),
    ("customers", "region"): ("华东", "华南", "华北", "西部"),
}
_YEAR = re.compile(r"(?<!\d)(20\d{2})(?=\s*(?:年|[Qq][1-4]|[-/]\d{1,2}))")
_MONTH = re.compile(r"(?<!\d)(20\d{2})\s*(?:年\s*(1[0-2]|0?[1-9])\s*月|[-/](1[0-2]|0?[1-9])(?!\d))")

_TABLE_TERMS = {
    "customers": ("客户", "用户", "注册", "获客", "地区", "区域", "地域", "华东", "华南", "华北", "西部"),
    "products": ("商品", "产品", "品类", "品牌"),
    "orders": ("订单", "下单", "已完成", "购买"),
    "order_items": ("明细", "折扣", "售价", "件数"),
    "refunds": ("退货", "退款", "退回"),
    "marketing_spend": ("营销", "投放", "广告"),
}
_METRICS = {
    "completed_orders": (("完成订单", "完成了多少笔", "已完成订单"), ("orders",)),
    "gross_sales": (("折后销售额", "总销售额", "毛销售额"), ("orders", "order_items")),
    "refund_total": (("退款额", "退款总额", "原单", "原订单"), ("orders", "refunds")),
    "net_sales": (("净销售额", "销售额", "营收"), ("orders", "order_items", "refunds")),
    "aov": (("客单价",), ("orders", "order_items", "refunds")),
    "repeat_purchase_rate": (("复购率", "复购"), ("orders", "customers")),
    "category_return_rate": (("退货率", "退回件数"), ("orders", "order_items", "products", "refunds")),
    "refund_event_total": (("退款发生", "退款事件"), ("orders", "refunds")),
    "marketing_spend": (("营销费用", "投放费用", "广告开支"), ("marketing_spend",)),
    "new_customers": (("新客户", "新增客户", "注册客户", "新注册"), ("customers",)),
    "units_sold": (("销量", "售出", "卖出"), ("orders", "order_items")),
    "order_status_counts": (("订单状态", "各状态", "取消"), ("orders",)),
}


def classify_question(question: str) -> str | None:
    if not question.strip():
        return "empty_question"
    if len(question) > 2000:
        return "question_too_long"
    question = normalize("NFKC", question)
    if _UNSAFE.search(question):
        return "unsafe_request"
    data = get_catalog().dataset
    if any(not data.covered_from.year <= int(year) <= data.as_of_date.year for year in _YEAR.findall(question)):
        return "outside_dataset"
    first_month = (data.covered_from.year, data.covered_from.month)
    last_month = (data.as_of_date.year, data.as_of_date.month)
    if any(
        not first_month <= (int(year), int(chinese or numeric)) <= last_month
        for year, chinese, numeric in _MONTH.findall(question)
    ):
        return "outside_dataset"
    if _WEB_ANALYTICS.search(question) and not any(
        column.name in _WEB_EVENT_FIELDS for table in TABLES.values() for column in table.columns
    ):
        return "unsupported_metric"
    return None


def select_schema(question: str) -> dict:
    lowered = question.lower()
    explicit = set(re.findall(r"[a-z_][a-z_0-9]*", lowered))
    tables = {
        name for name, terms in _TABLE_TERMS.items()
        if name in explicit or any(term in question for term in terms)
    }
    metrics = set()
    for name, (terms, dependencies) in _METRICS.items():
        if name in explicit or any(term in question for term in terms):
            metrics.add(name)
            tables.update(dependencies)
    if tables & {"orders", "order_items", "refunds"}:
        tables.add("orders")
    if "refunds" in tables and "products" in tables:
        tables.add("order_items")
    return {"tables": sorted(tables or TABLES.keys()), "metrics": sorted(metrics)}


def full_schema() -> dict:
    catalog = get_catalog()
    return {"tables": sorted(TABLES), "metrics": sorted(metric.name for metric in catalog.metrics)}


def model_context(selection: dict) -> dict:
    catalog = get_catalog()
    tables = set(selection["tables"])
    selected_metrics = set(selection["metrics"])
    selected_metrics.update(name for name, (_, dependencies) in _METRICS.items() if set(dependencies) <= tables)
    table_details = []
    for name in selection["tables"]:
        table = asdict(TABLES[name])
        for column in table["columns"]:
            values = _ENUMS.get((name, column["name"]))
            if values:
                column["values"] = values
        table_details.append(table)
    return {
        "dataset": {
            "id": catalog.dataset.dataset_version,
            "synthetic": catalog.dataset.synthetic,
            "covered_from": catalog.dataset.covered_from.isoformat(),
            "as_of_date": catalog.dataset.as_of_date.isoformat(),
            "recent_six_months_start": catalog.recent_six_months_start.isoformat(),
            "date_convention": catalog.date_convention,
            "currency": catalog.dataset.currency,
        },
        "tables": table_details,
        "metrics": [
            metric.model_dump(exclude={"gold_queries"})
            for metric in catalog.metrics if metric.name in selected_metrics
        ],
    }
